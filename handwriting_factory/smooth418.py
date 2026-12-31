"""Source-bound corrections and within-stroke regularization for known glyphs."""
import re
import sys
from uuid import uuid4

import cv2 as cv
import numpy as np
import pymupdf
import torch
from scipy.linalg import solveh_banded
from scipy.interpolate import CubicSpline, PchipInterpolator

from .expand417 import inventory, fit, generate
from .factory import checked, save
from .intake414 import snapshot, identity
from .scan49 import red
from .sdt_samples import path_centers, coverage, raster, sha
from .sdt_trial import load
from .structure416 import loss_fn
from .study411 import digest, load_json
from .study412 import verify_crops
from .study45 import source


def isolate(drawings, size=64, *, frame=None):
    # Repaint only the specified PDF fills. A bounding-box crop can retain
    # removed dots even after their path IDs are corrected.
    boxes = np.array([s['rect'] for s in (drawings if frame is None else frame)])
    a,b = boxes[:,:2].min(0),boxes[:,2:].max(0)
    def point(q):
        return tuple((np.asarray(q)-(a+b)/2)*54/max(b-a)+32)
    with pymupdf.open() as doc:
        page = doc.new_page(width=64,height=64)
        for s in drawings:
            shape = page.new_shape()
            for op,*pts in s['items']:
                if op=='c':
                    shape.draw_bezier(*map(point,pts))
                elif op=='l':
                    shape.draw_line(*map(point,pts))
                else:
                    raise ValueError('unexpected PDF command')
            shape.finish(color=None,fill=(0,0,0),even_odd=s.get('even_odd',False),closePath=False)
            shape.commit()
        pix = page.get_pixmap(matrix=pymupdf.Matrix(8,8),colorspace=pymupdf.csGRAY)
        img = np.frombuffer(pix.samples,np.uint8).reshape(512,512)
        return cv.resize(img,(size,size),interpolation=cv.INTER_AREA)


def revise(doc,rows,changes):
    edits = {e['source']:e for e in changes}
    if len(edits)!=len(changes) or not edits.keys() <= {r['source_id'] for r in rows}:
        raise ValueError('unknown or duplicate correction')
    result,used = [],set()
    for original in rows:
        r = dict(original,previous=original['source_id'])
        edit = edits.get(r['source_id'])
        if edit:
            if (edit['number'],edit['char'],r['decision'])!=(r['number'],r['char'],'user'):
                raise ValueError('wrong correction')
            keys = edit['paths']
            if keys is None:
                continue
            if not keys or keys!=sorted(set(keys)):
                raise ValueError('invalid stroke order')
            page = {s['seqno']:s for s in doc[r['page']-1].get_cdrawings() if red(s)}
            drawings = [page[i] for i in keys]
            points = [path_centers(s) for s in drawings]
            img = isolate(drawings)
            r.update(paths=keys,points=[p.tolist() for p in points],sample=img.tolist(),
                     key=sha(img.tobytes()),score=coverage(img,raster(points)))
            r['source_id'] = identity(r)
        paths = {(r['page'],k) for k in r['paths']}
        if paths & used:
            raise ValueError('overlapping samples')
        used.update(paths)
        result.append(r)
    verify_crops(result)
    return result


def inputs418(writer):
    root,_,_ = snapshot(writer)
    # A newer, cumulative review supersedes the historical list for new runs.
    # Old model reports remain readable as standalone HTML.
    name = 'corrections420.json' if (root/'corrections420.json').exists() else 'corrections418.json'
    cfg = load_json(root,name)
    if name=='corrections420.json':
        past = load_json(root,'corrections418.json')
        if (past['base']!=cfg['base'] or
                not all(change in cfg['changes'] for change in past['changes'])):
            raise ValueError('lost earlier corrections')
    if (cfg['writer']!=writer or cfg['snapshot']!=root.name
            or not re.fullmatch('[a-f0-9]{32}',cfg['base'])):
        raise ValueError('wrong correction inventory')
    base = load_json(checked(root/cfg['base']),'plan.json')
    root,old,table,_ = inventory(writer,base['prior'],base['excluded'])
    if base['role']!='known' or base['samples']!=digest(old):
        raise ValueError('changed previous inventory')
    with source(writer)[1] as doc:
        rows = revise(doc,old,cfg['changes'])
    return root,cfg,old,rows,table


def objective(pred,target):
    # Penalize rapid changes in the residual, preserving the actual corners.
    valid = (1-target[:,:-2,3])*(1-target[:,1:-1,3])
    d = (pred[:,:,:3]-target[:,:,:3]).diff(n=2,dim=1)
    penalty = d[:,:,:2].square().mean(2)+.012*d[:,:,2].square()
    return loss_fn(pred,target)+.35*(valid*penalty).mean()


def filter_curve(y,amount):
    # Solve (I + D2.T W D2) z = y, with endpoint constraints.
    n = len(y)
    if n<3:
        return y.copy()
    w = np.broadcast_to(amount,(n-2,))
    mat = np.zeros((3,n))
    mat[0] = 1.
    mat[0,:-2] += w
    mat[0,1:-1] += 4*w
    mat[0,2:] += w
    mat[1,:-2] -= 2*w
    mat[1,1:-1] -= 2*w
    mat[2,:-2] = w
    rhs = y.copy()
    mat[0,[0,-1]] += 1e5
    rhs[[0,-1]] *= 1+1e5
    return solveh_banded(mat,rhs,lower=True)


def smooth(stroke):
    s = np.asarray(stroke,float)
    if len(s)<3:
        return s
    xy = s[:,:2]
    step = np.clip(np.median(np.linalg.norm(np.diff(xy,axis=0),axis=1)),.4,2.)
    base = filter_curve(xy,1.5)
    v = np.diff(base,axis=0)
    v /= np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-6)
    bend = 1-(v[:-1]*v[1:]).sum(1)
    strength = np.clip((1.55/step)**4,1.2,45.)
    curve = filter_curve(xy,strength/(1+80*bend**2))
    delta = curve-xy
    curve = xy+delta/np.maximum(1,np.linalg.norm(delta,axis=1,keepdims=True)/.62)
    width = filter_curve(s[:,2],strength*1.35).clip(.34,3.)
    return np.c_[curve,width]


def paint(strokes,size=256):
    # Subpixel, overlapping tapered segments. Never cross a pen lift.
    scale = max(16,size//16)
    canvas = np.full((64*scale,64*scale),255,np.uint8)
    for stroke in strokes:
        s = np.asarray(stroke,float)
        if len(s)>1:
            t = np.arange(len(s))
            u = np.linspace(0,t[-1],1+5*t[-1])
            xy = CubicSpline(t,s[:,:2],bc_type='natural')(u)
            radius = PchipInterpolator(t,s[:,2])(u)/2
        else:
            xy,radius = s[:,:2],s[:,2]/2
        xy *= scale
        radius *= scale
        v = np.diff(xy,axis=0)
        normal = v[:,::-1]*[-1,1]/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8)
        a,b = normal*radius[:-1,None],normal*radius[1:,None]
        strips = np.stack([xy[:-1]+a,xy[1:]+b,xy[1:]-b,xy[:-1]-a],1)
        for poly in np.rint(strips*16).astype(np.int32):
            cv.fillConvexPoly(canvas,poly,0,shift=4)
        for x,y,r in np.rint(np.c_[xy,radius]*16).astype(int):
            cv.circle(canvas,(int(x),int(y)),int(r),0,-1,shift=4)
    return cv.resize(canvas,(size,size),interpolation=cv.INTER_AREA)


def run(writer):
    torch.set_num_threads(4)
    torch.manual_seed(418)
    root,cfg,old,rows,table = inputs418(writer)
    out = root/uuid4().hex
    out.mkdir()
    plan = dict(writer=writer,snapshot=root.name,corrections=cfg,role='known-only',
                train=[r['source_id'] for r in rows],samples=digest(rows),steps=1500)
    save(out/'plan.json',plan)
    print(out,len(rows),flush=True)
    net = load().requires_grad_(False)
    key = fit(out,net,table,rows,plan['steps'],objective=objective)
    raw = generate(out,net,table,rows,key)
    ink = [[smooth(s).tolist() for s in group] for group in raw]
    save(out/'results.json',dict(plan=digest(plan),weights=key,strokes=ink,
                                 origin='generated',review='pending',blind=False))
    print('stroke count errors',[r['number'] for r,g in zip(rows,ink) if len(r['points'])!=len(g)])


if __name__=='__main__':
    run(sys.argv[1])
