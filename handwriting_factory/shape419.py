"""Calibrate the known-form decoder against stroke interiors in PDF coordinates."""
import re
import sys
from uuid import uuid4

import cv2 as cv
import numpy as np
import torch

from .expand417 import inputs, generate
from .factory import checked, save
from .sdt_trial import DEVICE, load, sha
from .smooth418 import filter_curve, inputs418, isolate
from .structure416 import SIZE, decoder, encode, endpoints, split_ink
from .study411 import digest, load_json
from .study45 import source


def refine(s, mask):
    """Normal cross-sections on a single PDF stroke. Ignore ambiguous crossings."""
    if len(s)<4:
        return s
    xy = s[:,:2]
    step = np.clip(np.median(np.linalg.norm(np.diff(xy,axis=0),axis=1)),.25,2.)
    v = np.gradient(xy,axis=0)
    v /= np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-6)
    normal = v[:,::-1]*[-1,1]
    grid = np.linspace(-3,3,97)
    taps = xy[:,None,:]+normal[:,None,:]*grid[None,:,None]
    ink = cv.remap(255-mask,(taps*8-.5).astype('f'),None,cv.INTER_LINEAR)>127
    # Follow the ink component containing the predicted centre.
    left = np.cumprod(ink[:,48::-1],axis=1).sum(1)
    right = np.cumprod(ink[:,48:],axis=1).sum(1)
    mass = (left+right-1)/16
    offset = (right-left)/32
    valid = (mass>.25)&(mass<3.6)&(mass<1.55*s[:,2]+.35)&(abs(offset)<.8)
    weight = valid.astype(float)
    weight[[0,-1]] = 0
    q = xy+normal*(offset*weight*.94)[:,None]
    widths = s[:,2]+weight*.85*(mass-s[:,2])
    # Wide windows on calm stretches; anchor real changes of direction.
    v = np.diff(filter_curve(q,.45),axis=0)
    v /= np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-6)
    bend = np.maximum(0,1-(v[1:]*v[:-1]).sum(1))
    strength = min(380.,(2.45/step)**4)
    curve = filter_curve(q,strength/(1+1600*bend**1.55))
    delta = curve-q
    curve = q+delta/np.maximum(1,np.linalg.norm(delta,axis=1,keepdims=True)/.28)
    width = filter_curve(widths,min(160,(1.75/step)**4)).clip(.36,3.)
    return np.c_[curve,width]


def target(doc,r):
    page = {s['seqno']:s for s in doc[r['page']-1].get_cdrawings()}
    drawings = [page[k] for k in r['paths']]
    ps,pr = zip(*(endpoints(s,p) for s,p in zip(drawings,r['points'],strict=True)))
    t = encode(ps,pr,r['sample'])
    boxes = np.array([s['rect'] for s in drawings])
    lo,hi = boxes[:,:2].min(0),boxes[:,2:].max(0)
    original = np.vstack(ps)
    shift = (original.max(0)+original.min(0)-lo-hi)/2
    t[:,:2] = (t[:,:2]*np.ptp(original,axis=0).max()+2*shift)/max(hi-lo)
    ink = split_ink(t)
    corrected = np.vstack([refine(s,isolate([drawing],512,frame=drawings))
                           for s,drawing in zip(ink,drawings,strict=True)])
    t[:,:2] = (corrected[:,:2]-32)/27
    t[:,2] = corrected[:,2]
    return t


def calibrate(hidden,residual,reg=.005):
    """Ridge update with intercept. Keep the lift logits exactly intact."""
    x = np.c_[hidden,np.ones(len(hidden))].astype(float)
    rhs = residual.reshape(len(x),-1)
    return x.T@np.linalg.solve(x@x.T+reg*np.eye(len(x)),rhs)


def run(writer,previous):
    torch.set_num_threads(4)
    if not re.fullmatch('[a-f0-9]{32}',previous):
        raise ValueError('invalid run')
    root,cfg,_,rows,table = inputs418(writer)
    base = checked(root/previous)
    plan = load_json(base,'plan.json')
    last = load_json(base,'results.json')
    path = checked(base/'structure.pt')
    if (plan['samples']!=digest(rows) or plan['writer']!=writer or plan['corrections']!=cfg
            or last['plan']!=digest(plan) or last['weights']!=sha(path.read_bytes())):
        raise ValueError('inconsistent training data')
    out = root/uuid4().hex
    out.mkdir()
    print(out,flush=True)
    with source(writer)[1] as doc:
        t = np.stack([target(doc,r) for r in rows])
    net = load().requires_grad_(False)
    checkpoint = torch.load(path,map_location=DEVICE,weights_only=True)
    x,_,_ = inputs(net,table,rows,checkpoint['center'],checkpoint['scale'])
    model = decoder(x.shape[1]).requires_grad_(False)
    model.load_state_dict(checkpoint['state'])
    h = model[:-1](x)
    pred = model[-1](h).view(-1,SIZE,4).cpu().numpy()
    if not np.array_equal(pred[:,:,3]>0,t[:,:,3]>0):
        raise ValueError('lift mismatch')
    delta = calibrate(h.cpu().numpy(),t[:,:,:3]-pred[:,:,:3])
    update = torch.tensor(delta,dtype=x.dtype,device=DEVICE).view(-1,SIZE,3)
    model[-1].weight.view(SIZE,4,-1)[:,:3] += update[:-1].permute(1,2,0)
    model[-1].bias.view(SIZE,4)[:,:3] += update[-1]
    checkpoint['state'] = model.state_dict()
    file = out/'structure.pt'
    with file.open('xb') as f:
        torch.save(checkpoint,f)
    key = sha(file.read_bytes())
    strokes = generate(out,net,table,rows,key)
    if any(len(a)!=len(b) for a,b in zip(strokes,last['strokes'],strict=True)):
        raise ValueError('stroke count changed')
    info = dict(plan,previous=previous,method='pdf-normal-ridge',regularization=.005)
    save(out/'plan.json',info)
    save(out/'results.json',dict(plan=digest(info),weights=key,strokes=strokes,
                                 origin='generated',review='pending',blind=False))
    print('verified',len(strokes))


if __name__=='__main__':
    run(*sys.argv[1:])
