"""Transfer paired walking radicals and recombine generated components."""
import json
import re
from uuid import uuid4
import numpy as np
import cv2 as cv
import pymupdf
from PIL import Image,ImageDraw,ImageFont
from .study45 import source
from .factory import checked,folder,read
from .sdt_samples import sha,fit,path_centers
from .sdt_trial import engine,connected,DIGEST
from .ink48 import dense,paint,match,features
from .radical49 import normalize,resample,metrics,red

def box(parts,box):
 x,y,w,h=box
 return [np.c_[s*[w,h]+[x,y],2.05+.45*abs(features(s)[:,3])] for s in normalize([v[:,:2] for v in parts])]
def options(g,b):
 for i,left in enumerate([dense(g['功']['paths'])[1:], [np.array(b['加']['strokes'][0])]]):
  for j,right in enumerate([dense(g['口']['paths']),[np.array(b['加']['strokes'][1])]]):
   for w in [31,28,34]:
    for x in [34,31,37]:
     for h in [24,30,20]:
      s=box(left,[5,10,w,44])+box(right,[x,33-h/2,59-x,h])
      yield (i,j,w,x,h),s


def combine(g,b,ocr):
    good = []
    initial = list(map(np.array,b['加']['strokes']))
    target = connected(paint(initial))
    for args,paths in options(g,b):
        im = paint(paths)
        tokens = ocr(255-im)
        if len(tokens)==1 and tokens[0][0]=='加' and tokens[0][1]>.8:
            good.append((float(tokens[0][1]),args,paths,abs(connected(im)-target)))
    if not good:
        return None, list(map(np.array,b['加']['strokes']))
    conf,args,paths,_ = max(good,key=lambda x:x[0]-.6*x[3])
    return dict(confidence=conf,params=args,passing=len(good)),paths


def learn(doc,rows):
    pairs = []
    for r in rows:
        if r['part']!='整':
            continue
        page = int(r['line'].split('-')[0])
        if not any(v['part']=='辶' and int(v['line'].split('-')[0])==page
                   and v['paths']==r['paths'][-2:] for v in rows):
            continue
        s = {v['seqno']:v for v in doc[page-1].get_cdrawings() if red(v)}
        parts = [path_centers(s[k]) for k in r['paths']]
        full = dense(parts)
        pairs.append(np.stack([resample(p,40) for p in full[-2:]]))
    if len(pairs)<3:
        raise ValueError('insufficient pairs')
    return np.median(pairs,axis=0),len(pairs)


def walking(paths,template,blend,tail):
    out = paths[:-2]
    for j,(src,target) in enumerate(zip(paths[-2:],template)):
        src = resample(src,40)
        xy = src[:,:2]*(1-blend)+target*blend
        if j:
            xy[:,0] += tail*np.linspace(0,1,len(xy))**2
        size = np.clip(src[:,2]*(1-.16*np.linspace(0,1,len(src))),1.35,2.9)
        out.append(np.c_[np.clip(xy,2,62),size])
    return out


def generated(data):
    strokes = dense(data['paths'])
    if len(strokes)<3 or np.ptp(strokes[-1][:,0])<30 or np.ptp(strokes[-2][:,0])>16:
        raise ValueError('inspect pen schedule')
    return [np.c_[p,2.05+.45*abs(features(p)[:,3])] for p in strokes]


def stable(base,template,c,ocr):
    # Use the model's original connected mass, never the comparison crop.
    target = connected(paint(base))
    for amount in (.7,.55,.4,.25,.1):
        choices = []
        for delta in (0,-1.5,1.5,-3.,3.):
            new = walking(base,template,amount,0)
            new[-1][:,0] += delta*np.linspace(1,0,len(new[-1]))
            for scale in (1.,1.12,.88,1.24,.76):
                foot = new[-1].copy()
                foot[:,2] *= scale
                option = new[:-1]+[foot]
                img = paint(option)
                gap = abs(connected(img)-target)
                if gap < .035:
                    choices.append((gap+.004*abs(delta)+.06*abs(scale-1),option,img))
        for _,option,img in sorted(choices,key=lambda row:row[0]):
            if match(ocr,img,c):
                return option
    return base


def choose(old,ref,template,c,ocr):
    baseline = metrics(paint(old),ref)
    best = (0.,None,old)
    for blend in (.3,.5,.7,.9,1.):
        for tail in (0,-5,-10,4):
            candidate = walking(old,template,blend,tail)
            im = paint(candidate)
            a,b,d = metrics(im,ref)-baseline
            score = a-.35*b-.4*d
            if score>best[0] and a>=0 and match(ocr,im,c):
                best = score,[blend,tail],candidate
    return best


def fresh_reference(doc,page,keys):
    paths = {s['seqno']:s for s in doc[page-1].get_cdrawings() if red(s)}
    boxes = np.array([paths[k]['rect'] for k in keys])
    clip = pymupdf.Rect(*boxes[:,:2].min(0),*boxes[:,2:].max(0))
    pix = doc[page-1].get_pixmap(matrix=pymupdf.Matrix(8,8),clip=clip)
    rgb = np.frombuffer(pix.samples_mv,np.uint8).reshape(pix.height,pix.width,3)
    return fit(255-cv.inRange(rgb,(135,0,0),(245,122,122)))


def run(writer,previous,generation):
    if not all(re.fullmatch('[a-f0-9]{32}',v) for v in (previous,generation)):
        raise ValueError('invalid id')
    root,doc = source(writer)
    parent = root.parent
    def load(name,file):
        return json.loads(read(checked(parent/name)/file,30000000))
    def result(area,key,file):
        data = json.loads(read(checked(checked(parent/area)/key)/file,30000000))
        if data['writer']!=writer or data['origin']!='generated':
            raise ValueError('wrong author')
        return data
    prior = result('eval49',previous,'report.json')
    if not re.fullmatch('[a-f0-9]{32}',prior['prior']):
        raise ValueError('invalid parent')
    r48 = result('eval48',prior['prior'],'results.json')
    b = result('eval49',previous,'selected.json')['trial']['items']
    original = r48['unseen']
    g = result('eval46',generation,'results.json')
    if g['base']!=DIGEST:
        raise ValueError('wrong model')
    g = g['personal_outputs']
    rows = load('eval49','accepted.json')
    cfg = load('eval46','selection.json')
    held = load('eval410','holdout.json')
    seen = {r['char'] for r in load('eval46','samples.json')['rows']} | set(original) | {r['char'] for r in rows}
    if set(held)&seen or not set(held)<=set(g):
        raise ValueError('holdout overlap')
    excluded = set(load('eval45','exclude.json')) | set(cfg['reject'])
    if excluded.intersection(r48['samples']) or not re.fullmatch('[a-f0-9]{32}',cfg['study']):
        raise ValueError('excluded')
    data = read(checked(root/cfg['study'])/'manifest.json',2000000)
    if sha(data)!=cfg['study_sha256']:
        raise ValueError('study changed')
    blocked = {(r['page'],k) for r in json.loads(data)['samples'] if r['crop_sha256'] in excluded for k in r['paths']}
    used = {(int(r['line'].split('-')[0]),k) for r in rows for k in r['paths']}
    test = {(page,k) for examples in held.values() for page,keys in examples for k in keys}
    if used&test or (used|test)&blocked:
        raise ValueError('stroke overlap')
    template,count = learn(doc,rows)
    ocr = engine()
    plus,addition = combine(g,b,ocr)
    changes = {'加':addition}
    settings = {}
    for c in '过速':
        ref = np.asarray(original[c]['reference'],np.uint8)
        candidates = [list(map(np.array,v[c]['strokes'])) for v in (original,b)]
        _,setting,curves = choose(candidates[0],ref,template,c,ocr)
        if metrics(paint(curves),ref)[0]<metrics(paint(candidates[1]),ref)[0]:
            setting,curves = '4.9',candidates[1]
        settings[c] = setting
        changes[c] = curves
    # Freeze the common policy before reading any comparison crop.
    predicted = {}
    for c in held:
        base = generated(g[c])
        new = stable(base,template,c,ocr)
        predicted[c] = base,new
    dest = folder(checked(parent/'eval410'),uuid4().hex)
    report = dict(writer=writer,origin='generated',review='pending',previous=previous,generation=generation,
                  plus=plus,settings=settings,pairs=count,template=template.tolist(),holdout=held)
    for name,chars in [('dev',list(b)),('fresh',list(held))]:
        records = {}
        for c in chars:
            if name=='fresh':
                old,new = predicted[c]
                refs = [fresh_reference(doc,page,keys) for page,keys in held[c]]
            else:
                old = list(map(np.array,b[c]['strokes']))
                new = changes.get(c,old)
                refs = [np.asarray(original[c]['reference'],np.uint8)]
            imgs = [paint(s) for s in (old,new)]
            records[c] = dict(strokes=[s.tolist() for s in new],ocr=[match(ocr,im,c) for im in imgs],
                metrics=[np.mean([metrics(im,r) for r in refs],axis=0).tolist() for im in imgs],
                reference=refs[0].tolist(),previous=imgs[0].tolist())
        report[name] = records
        print(name,np.mean([r['metrics'] for r in records.values()],0),np.sum([r['ocr'] for r in records.values()],0))
    doc.close()
    (dest/'results.json').write_text(json.dumps(report,ensure_ascii=False),encoding='utf8')
    print(dest,settings,plus)


if __name__=='__main__':
    import sys
    run(*sys.argv[1:])
