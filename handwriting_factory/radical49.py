"""Estimate component prototypes from isolated, manually identified PDF pen runs."""
from collections import defaultdict
import json
import re
from uuid import uuid4
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .factory import checked, folder, read
from .study45 import source
from .scan49 import red
from .sdt_samples import path_centers, sha
from .ink48 import paint, match, dense, features
from .sdt_trial import engine, connected
from .audit47 import metrics


def resample(p,n):
    s = np.r_[0,np.linalg.norm(np.diff(p,axis=0),axis=1).cumsum()]
    return np.column_stack([np.interp(np.linspace(0,s[-1],n),s,x) for x in p.T])


def normalize(parts):
    xy = np.vstack(parts)
    return [(p-xy.min(0))/np.maximum(.01,np.ptp(xy,axis=0)) for p in parts]


def prototype(examples):
    counts = [len(row) for row in examples]
    count = max(sorted(set(counts)),key=counts.count)
    data = [normalize(row) for row in examples if len(row)==count]
    stack = np.array([[resample(p,48) for p in row] for row in data])
    # A medoid avoids averaging opposite pen directions or incompatible loops.
    error = np.linalg.norm(stack-np.median(stack,axis=0),axis=-1).mean((1,2))
    center = stack[error.argmin()]
    compatible = stack[np.linalg.norm(stack-center,axis=-1).mean((1,2))<.21]
    return normalize(.65*center+.35*compatible.mean(0))


def collect(doc,selection,held,excluded):
    groups = defaultdict(list)
    sources = []
    seen = set()
    for r in selection:
        if r['char'] in held or not re.fullmatch('[1-9][0-9]*-[0-9]+',r['line']):
            raise ValueError('held-out or invalid source')
        page = int(r['line'].split('-')[0])
        key = page,tuple(r['paths']),r['part']
        if key in seen or r['start']<0:
            raise ValueError('duplicate or invalid source')
        seen.add(key)
        items = {s['seqno']:s for s in doc[page-1].get_cdrawings() if red(s)}
        paths = [path_centers(items[k]) for k in r['paths']]
        paths[0] = paths[0][r['start']:]
        if 'end' in r:
            paths[-1] = paths[-1][:r['end']]
        if max(map(len,paths))<5 or min(map(len,paths))<1:
            raise ValueError(r)
        digest = sha(json.dumps([p.tolist() for p in paths]).encode())
        if digest in excluded:
            raise ValueError('excluded')
        groups[r['part']].append(paths)
        sources.append(dict(r,page=page,trace_sha256=digest))
    return groups,sources


def transplant(strokes, indices, proto, strength):
    original = [strokes[i] for i in indices]
    xy = np.vstack(original)[:,:2]
    lo,span = xy.min(0),np.ptp(xy,axis=0)
    added = []
    for j,p in enumerate(proto):
        target = lo+p*span
        n = max(3,round(np.linalg.norm(np.diff(target,axis=0),axis=1).sum()))
        xy2 = resample(target,n)
        src = resample(original[min(j,len(original)-1)],n)
        if len(original)==len(proto) and np.mean(np.linalg.norm(xy2-src[:,:2],axis=1))<12:
            xy2 = strength*xy2+(1-strength)*src[:,:2]
        f = features(xy2)
        width = np.clip(.65*src[:,2]+.35*(1.7+.7*abs(f[:,3])),1.1,3.1)
        added.append(np.c_[xy2,width])
    return strokes[:indices[0]]+added+strokes[indices[-1]+1:]


def field_fit(samples, generated):
    from .ink48 import basis
    by_char = defaultdict(list)
    for c,parts in samples:
        a = np.vstack(dense(generated[c]['paths']))
        b = np.vstack(dense(parts))
        dist = np.linalg.norm(a[:,None]-b[None],axis=2)
        # Symmetric correspondences penalize missing ink as well as stray strokes.
        i = np.r_[np.arange(len(a)),dist.argmin(0)]
        j = np.r_[dist.argmin(1),np.arange(len(b))]
        kept = dist[i,j]<12
        X = basis(a[i[kept]])
        y = b[j[kept]]-a[i[kept]]
        by_char[c].append((X.T@X/len(X),X.T@y/len(X)))
    # A repeated word must not dominate the writer-wide displacement.
    m,n = [np.mean([np.mean([pair[k] for pair in values],0)
                    for values in by_char.values()],0) for k in (0,1)]
    return np.linalg.solve(m+.018*np.eye(len(m)),n)


def warp(strokes,field,amount):
    from .ink48 import basis
    out = []
    for s in strokes:
        xy = s[:,:2]
        offset = np.clip(basis(xy)@field,-3,3)
        out.append(np.c_[np.clip(xy+amount*offset,2,62),s[:,2]])
    return out


def adapt(c, strokes, proto, strength, layout=0, single=False):
    if not strength:
        return strokes
    plans = {'对':('寸',[1]), '过':('寸',[0]), '速':('辶',[1]), '加':('口',[1]),
             '右':('口',[1,2])}
    if c=='线':
        if len(strokes[0])<110:
            return strokes
        # Find the end of the left component before the long crossing.
        s = strokes[0]
        stop = np.flatnonzero(s[:,0]>26)
        if not len(stop) or stop[0]<45:
            return strokes
        cut = int(stop[0])
        part = transplant([s[:cut]], [0], proto['纟'], strength)[0]
        bridge = np.linspace(part[-1],s[cut],8)[1:-1]
        bridge[:,2] *= .65
        return [np.vstack([part,bridge,s[cut:]])]+strokes[1:]
    if c in plans:
        name,ids = plans[c]
        if max(ids)>=len(strokes):
            return strokes
        new = transplant(strokes,ids,proto[name],strength)
        if c=='过':
            if single:
                new = strokes
            new = transplant(new,[1,2],proto['辶'],strength)
        if layout and c in '过速':
            # Restore the leading dot and preserve room for the descending stroke.
            foot = new[-1]
            left = foot[:,0].min()
            bottom = foot[:,1].max()
            foot[:,0] = left+(foot[:,0]-left)*(1-.18*layout)
            foot[:,1] = bottom+(foot[:,1]-bottom)*(1+.35*layout)
            new[-2][:,1] -= 6*layout
        if layout and c=='加':
            # Reduce a wide blank between the two components.
            lhs,rhs = new[0].copy(),new[1].copy()
            lhs[:,0] += layout*.22*(lhs[:,0]-lhs[:,0].min())
            rhs[:,0] -= layout*.55*(rhs[:,0].max()-rhs[:,0])
            rhs[:,0] -= layout*3
            new = [lhs,rhs]
        return new
    return strokes


def run(writer, prior_id, generated_id):
    if not all(re.fullmatch('[a-f0-9]{32}',k) for k in (prior_id,generated_id)):
        raise ValueError('invalid id')
    root,doc = source(writer)
    work = checked(root.parent/'eval49')
    base = checked(root.parent/'eval46')
    def load(path):
        return json.loads(read(path,20000000))
    prior = load(checked(checked(root.parent/'eval48')/prior_id)/'results.json')
    gen = load(checked(base/generated_id)/'results.json')
    cfg = load(base/'selection.json')
    if any(d['writer']!=writer or d['origin']!='generated' for d in (gen,prior)):
        raise ValueError('wrong writer')
    held = set(prior['unseen']) | set(cfg['test']+cfg['dev'])
    excluded = set(load(root/'exclude.json')) | set(cfg['reject'])
    if not re.fullmatch('[a-f0-9]{32}',cfg['study']):
        raise ValueError('invalid study')
    manifest = read(checked(root/cfg['study'])/'manifest.json',2000000)
    if sha(manifest)!=cfg['study_sha256']:
        raise ValueError('study changed')
    blocked = {(r['page'],k) for r in json.loads(manifest)['samples']
               if r['crop_sha256'] in excluded for k in r['paths']}
    if excluded.intersection(prior['samples']):
        raise ValueError('revoked sample')
    selection = load(work/'accepted.json')
    groups, sources = collect(doc,selection,held,excluded)
    if any((s['page'],k) in blocked for s in sources for k in s['paths']):
        raise ValueError('excluded stroke')
    doc.close()
    proto = {key:prototype(items) for key,items in groups.items() if key!='整'}
    whole = [(r['char'],p) for r,p in zip([s for s in sources if s['part']=='整'],groups['整'],strict=True)]
    field = field_fit(whole,gen['personal_outputs'])
    ocr = engine()
    initial = {c:list(map(np.array,r['strokes'])) for c,r in prior['unseen'].items()}
    dest = folder(work,uuid4().hex)
    results = []
    settings = [(0,0,0),(.8,0,0),(1.5,0,0),(0,.55,0),(0,1,0),(.8,.55,0),(.8,1,0),(1.5,.8,0)]
    settings += [(0,s,l) for s in (.55,.8,1.) for l in (.5,.8,1.)]
    for i,(amount,strength,layout) in enumerate(settings+settings[8:14]):
        single = i>=len(settings)
        chosen = {}
        for c,old in initial.items():
            old_img = paint(old)
            options = [adapt(c,old,proto,strength,layout,single),old] if strength else [old]
            for option in options:
                ss = warp(option,field,amount)
                im = paint(ss)
                if (not prior['unseen'][c]['ocr'][1] or match(ocr,im,c)) and abs(connected(im)-connected(old_img))<.13:
                    break
            else:
                ss,im = old,old_img
            chosen[c] = dict(strokes=[p.tolist() for p in ss],ocr=match(ocr,im,c),
                             changed=option is not old and ss is not old)
        for c,item in chosen.items():
            ref = np.asarray(prior['unseen'][c]['reference'],np.uint8)
            item['metrics'] = metrics(paint(list(map(np.array,item['strokes']))),ref).tolist()
        mean = np.mean([r['metrics'] for r in chosen.values()],axis=0)
        correct = sum(r['ocr'] for r in chosen.values())
        print(amount,strength,layout,mean,correct,''.join(c for c,v in chosen.items() if v['changed']))
        results.append(dict(amount=amount,strength=strength,layout=layout,single=single,mean=mean.tolist(),correct=correct,items=chosen))
    report = dict(writer=writer,origin='generated',review='pending',prior=prior_id,generated=generated_id,
                  sources=sources,field=field.tolist(),trials=results)
    (dest/'report.json').write_text(json.dumps(report,ensure_ascii=False),encoding='utf8')
    print(dest)


if __name__=='__main__':
    import sys
    run(*sys.argv[1:])
