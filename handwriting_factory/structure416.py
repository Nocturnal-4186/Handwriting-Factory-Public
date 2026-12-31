"""Known-glyph decoder on frozen SDT features. No same-glyph input at inference."""
import sys
from uuid import uuid4

import numpy as np
import cv2 as cv
import torch
from scipy.interpolate import CubicSpline
from torch import nn
from torch.nn import functional as F

from .factory import save
from .ink415 import widths
from .sdt_trial import DEVICE, DIGEST, batch, load, sha
from .study411 import digest
from .study414 import dataset
from .study45 import source

SIZE = 224


def endpoints(drawing, points):
    """Recover the part beyond each terminal fragment's centre."""
    parts, last = [], None
    for item in drawing['items']:
        if item[1] != last:
            parts.append([item[1]])
        parts[-1].extend(item[2:])
        last = item[-1]
    w = widths(drawing)
    p = np.asarray(points, float)
    if len(parts)!=len(p):
        raise ValueError('changed PDF fragments')
    tips = []
    for i in (0,-1):
        poly = np.asarray(parts[i], 'f')
        box = cv.boxPoints(cv.minAreaRect(poly))
        edges = np.diff(box[:3],axis=0)
        major = edges[np.linalg.norm(edges,axis=1).argmax()]
        tangent = p[i]-p[1 if i==0 else -2] if len(p)>1 else major*(-1 if i==0 else 1)
        if major@tangent<0:
            major = -major
        length = np.linalg.norm(major)
        tip = p[i]+major*max(0.,.5-.39*w[i]/max(1e-6,length))
        tips.append(tip)
    p = np.vstack([tips[0],p,tips[-1]])
    t = np.r_[0,np.linalg.norm(np.diff(p,axis=0),axis=1).cumsum()]
    return p,(t/max(t[-1],1e-6),np.r_[.8*w[0],w,.75*w[-1]])


def glyph(doc,r):
    page = {s['seqno']:s for s in doc[r['page']-1].get_cdrawings()}
    paths,profile = zip(*(endpoints(page[k],p) for k,p in zip(r['paths'],r['points'],strict=True)))
    return encode(paths,profile,r['sample'])


def encode(paths, profile, sample):
    """Assign arc-length samples while reserving endpoints even for a dot."""
    xy = np.vstack(paths)
    center = (xy.max(0)+xy.min(0))/2
    scale = 54/max(np.ptp(xy,axis=0).max(),1e-6)
    lengths = np.array([np.linalg.norm(np.diff(p,axis=0),axis=1).sum() for p in paths])
    if len(paths)*2 > SIZE or lengths.sum() <= 0:
        raise ValueError('unsupported glyph')
    ends = np.rint(np.cumsum(lengths)/lengths.sum()*(SIZE-2*len(paths))).astype(int)
    counts = 2+np.diff(np.r_[0,ends])
    # Bounding rectangles include the sweep and overstate ink thickness.
    # Use measured ink per unit length for the glyph's overall weight.
    mass = (1-np.asarray(sample)/255).sum()/(lengths.sum()*scale)
    typical = np.median(np.concatenate([w for _,w in profile]))
    result = []
    for p,(t,w),n in zip(paths,profile,counts,strict=True):
        s = np.linspace(0,1,n)
        knots,ids = np.unique(t,return_index=True)
        points = np.stack([np.interp(s,t,a) for a in np.array(p).T],axis=1)
        if len(knots)>=3:
            curve = CubicSpline(knots,np.asarray(p)[ids],bc_type='natural')(s)
            points += .76*np.clip(curve-points,-1.2/scale,1.2/scale)
        ratio = np.interp(s,t,w)/max(.01,typical)
        width = np.clip(ratio,.32,1.5)**1.42
        width *= 1-.43*np.exp(-s*lengths[len(result)]*scale/2)-.55*np.exp(-(1-s)*lengths[len(result)]*scale/2)
        if n<=3:
            width[:] = 1.
        lift = np.zeros(n)
        lift[-1] = 1
        result.append(np.c_[(points-center)*scale/27,width,lift])
    full = np.vstack(result).astype('f')
    full[:,2] *= np.clip(mass,1.1,2.4)/max(.01,full[:,2].mean())
    full[:,2] = full[:,2].clip(.35,3.2)
    return full


def decoder(dim):
    return nn.Sequential(nn.Linear(dim,384),nn.GELU(),nn.Linear(384,512),
                         nn.GELU(),nn.Linear(512,SIZE*4)).to(DEVICE)


def split_ink(pred):
    points = np.c_[pred[:,:2]*27+32,np.clip(pred[:,2],.36,3.0)]
    return np.split(points,np.flatnonzero(pred[:-1,3]>0)+1)


def loss_fn(pred, target):
    xy = pred[:,:,:2]-target[:,:,:2]
    # Absolute positions retain component placement. Compare direction only
    # within a sweep, so a pen lift never contributes a connecting line.
    diff = xy.diff(dim=1)*(1-target[:,:-1,3:4])
    width = pred[:,:,2]-target[:,:,2]
    lifts = F.binary_cross_entropy_with_logits(pred[:,:,3],target[:,:,3],
                                                pos_weight=pred.new_tensor(18.))
    return xy.square().mean()+.8*diff.square().mean()+.026*width.square().mean()+.012*lifts


@torch.no_grad()
def features(net, table, chars):
    codes = net.content_encoder(batch([table[c] for c in chars]))
    return codes.transpose(0,1).flatten(1)


def run(writer, focus):
    torch.set_num_threads(4)
    torch.manual_seed(416)
    root, rows, refs, _, table = dataset(writer)
    chosen = {}
    for r in sorted(rows,key=lambda r:(r['decision']=='user',r['score'])):
        chosen[r['char']] = r
    for c in focus:
        row, = [r for r in refs if r['char']==c and r['decision']=='user']
        chosen[c] = row
    chars = ''.join(chosen)
    dest = root/uuid4().hex
    dest.mkdir()
    print(dest, len(chars),flush=True)
    with source(writer)[1] as doc:
        targets = {c:glyph(doc,r) for c,r in chosen.items()}
    target = torch.tensor(np.stack([targets[c] for c in chars]),device=DEVICE)
    net = load().requires_grad_(False)
    code = features(net,table,chars)
    center = code.mean(0)
    scale = code.std(0).clamp_min(.1)
    x = (code-center)/scale
    model = decoder(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(),lr=.0015)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,600,eta_min=.00004)
    plan = dict(writer=writer, snapshot=root.name, base=DIGEST, train=chars, focus=focus,
                ids=[r['source_id'] for r in chosen.values()], role='known-only',
                sources=digest(list(chosen.values())),blind=False)
    save(dest/'plan.json',plan)
    runs = {}
    for step in range(1,601):
        pred = model(x).view(-1,SIZE,4)
        loss = loss_fn(pred,target)
        if not torch.isfinite(loss):
            raise ValueError('invalid loss')
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step in (80,240,600):
            file = dest/f'step{step}.pt'
            with file.open('xb') as f:
                torch.save(dict(state=model.state_dict(),center=center,scale=scale),f)
            saved = torch.load(file,map_location=DEVICE,weights_only=True)
            test = decoder(x.shape[1])
            test.load_state_dict(saved['state'])
            with torch.no_grad():
                inputs = (features(net,table,focus)-saved['center'])/saved['scale']
                result = test(inputs).view(-1,SIZE,4).cpu().numpy()
            strokes = {c:[s.tolist() for s in split_ink(v)] for c,v in zip(focus,result)}
            runs[str(step)] = dict(hash=sha(file.read_bytes()),loss=loss.item(),strokes=strokes)
            print(step,loss.item(),[len(v) for v in strokes.values()],flush=True)
    save(dest/'results.json',dict(plan=digest(plan),runs=runs,origin='generated',
                                 review='pending',blind=False))


if __name__ == '__main__':
    run(*sys.argv[1:])
