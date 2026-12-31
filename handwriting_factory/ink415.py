"""Estimate width from individual PDF fragments, including at crossings."""
import re
import sys
from uuid import uuid4

import cv2 as cv
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from .factory import checked, save
from .flow415 import examples, sweep
from .ink48 import dense, features, paint
from .sdt_samples import coverage, raster
from .sdt_trial import engine
from .study411 import digest, load_json
from .study45 import source


def widths(drawing):
    parts, last = [], None
    for item in drawing['items']:
        if item[1] != last:
            parts.append([item[1]])
        parts[-1].extend(item[2:])
        last = item[-1]
    return np.array([min(cv.minAreaRect(np.asarray(p,'f'))[1]) for p in parts])


def profiles(doc, rows):
    cache = {}
    for r in sorted(rows, key=lambda v:v['page']):
        if r['page'] != cache.get('page'):
            cache = {s['seqno']:s for s in doc[r['page']-1].get_cdrawings()}
            cache['page'] = r['page']
        values = []
        for k, p in zip(r['paths'], r['points'], strict=True):
            w = widths(cache[k])
            if len(w) != len(p):
                raise ValueError('fragment mismatch')
            dist = np.r_[0, np.linalg.norm(np.diff(p,axis=0),axis=1).cumsum()]
            values.append((dist/max(1e-5,dist[-1]), w))
        yield r, values


def sample(profile, n):
    t,w = profile
    return np.interp(np.linspace(0,1,n),t,w)


def learn(doc, rows):
    xs,ys = [],[]
    for r, values in profiles(doc, rows):
        ps = dense(r['points'])
        mass = np.concatenate([sample(v,len(p)) for v,p in zip(values,ps,strict=True)])
        good = mass > .01
        if good.any():
            xs.append(np.vstack([features(p) for p in ps])[good])
            ys.append(np.clip(mass[good]/np.median(mass[good]),.2,1.65))
    return ExtraTreesRegressor(n_estimators=40,min_samples_leaf=20,random_state=415).fit(
        np.vstack(xs),np.concatenate(ys))


def curves(paths, pen, pressure=None):
    ps = dense(paths)
    width = pen.predict(np.vstack([features(p) for p in ps]))
    w = np.split(width, np.cumsum(list(map(len,ps)))[:-1])
    if pressure is not None:
        original = [sample(v,len(p)) for v,p in zip(pressure,ps,strict=True)]
        median = max(.01,np.median(np.concatenate(original)))
        w = [.2*a+.8*b/median for a,b in zip(w,original)]
    strokes = []
    for p,a in zip(ps,w):
        # Round small polygon corners within a sweep only. Preserve every lift.
        original = p.copy()
        for _ in range(5):
            p[1:-1] = .25*(p[:-2]+2*p[1:-1]+p[2:])
        a = np.convolve(np.pad(a,1,mode='edge'),[.2,.6,.2],'valid')
        i = np.arange(len(p))
        taper = 1-.48*np.exp(-(len(p)-1-i)/2.3)-.15*np.exp(-i/1.7)
        if len(p)<5:
            taper = np.ones(len(p))
        # Lighten upward returns and thin pulls, preserving load on downstrokes.
        up = np.maximum(0,-features(original)[:,3])
        weight = 1.53*np.clip(a, .2,1.55)**(1.55 if pressure else 2.45)
        width = np.clip(weight*taper*(1-.32*up),.31,2.55)
        if len(p)<5:
            width = np.maximum(width,1.42)
        strokes.append(np.c_[p,width])
    return strokes


def complexity(img):
    ink = (img<160).astype('uint8')
    return [ink.sum(),cv.connectedComponents(ink)[0]-1,
            *[np.abs(np.diff(ink.astype(float),axis=k)).sum() for k in (0,1)]]


def choose(c, choices, ocr, expected):
    # No target pixels or target trajectory enter selection.
    masks = [raster([np.array(p) for p in v['paths']],1.8) for v in choices]
    scores = []
    for i,(v,img) in enumerate(zip(choices,masks)):
        tokens = ocr(255-img)
        conf = float(tokens[0][1]) if len(tokens)==1 and tokens[0][0]==c else 0.
        agreement = np.mean([coverage(img,m) for m in masks[::3]])
        motion = min(sweep(v['paths']),155)/155
        score = agreement + .22*motion + .25*conf - .12*abs(len(v['paths'])-expected)
        scores.append((conf>.58, score, i))
    return [choices[i] for _,_,i in sorted(scores,reverse=True)]


def run(writer, free, personal, previous, removed, replacement):
    if not all(re.fullmatch('[a-f0-9]{32}',v) for v in (free,personal,previous)):
        raise ValueError('invalid run')
    root, rows, refs, chars, table = examples(writer, removed, replacement)
    a,b,old = [checked(root/v) for v in (free,personal,previous)]
    plan = load_json(a,'plan.json')
    guided = load_json(b,'guided.json')
    training = load_json(b,'training.json')
    legacy = load_json(old,'practice.json')
    if (plan['snapshot'] != root.name or plan['sources'] != digest(refs)
            or set(plan['train']) != {r['source_id'] for r in rows}
            or training['sources'] != digest(refs) or guided['plan'] != digest(training)
            or legacy['training'] != digest(load_json(old,'training.json'))
            or any(v['writer'] != writer for v in (plan,training,legacy))):
        raise ValueError('changed source')
    options = {c:[] for c in chars}
    for step in plan['steps']:
        data = load_json(a,f'free{step}.json')
        if data['plan'] != digest(plan):
            raise ValueError('changed plan')
        for c in chars:
            options[c].extend(data['choices'][c])
    with source(writer)[1] as doc:
        pen = learn(doc, rows)
        profile = {r['source_id']:v for r,v in profiles(doc,refs)}
    ocr = engine()
    model = ExtraTreesRegressor(n_estimators=80, min_samples_leaf=6, random_state=415)
    model.fit([complexity(table[r['char']]) for r in rows],[len(r['points']) for r in rows])
    expected = model.predict([complexity(table[c]) for c in chars])
    selected = {}
    for c,n in zip(chars,expected):
        ranked = choose(c,options[c],ocr,max(1,n*.84))
        # Recheck the actual variable-width rendering, not just the centreline.
        def legible(v):
            image = paint(curves(v['paths'],pen))
            return ''.join(t for t,_ in ocr(255-image)) == c
        selected[c] = next((v for v in ranked if legible(v)),ranked[0])
    before = {r['char']:r['free'] for r in legacy['results']}
    entries = []
    for r,g in zip(refs,guided['results'],strict=True):
        c, key = r['char'], r['source_id']
        if g['source'] != key or g['char'] != c:
            raise ValueError('wrong example')
        free_ink = curves(selected[c]['paths'],pen)
        guided_ink = curves(g['paths'],pen,profile[key])
        def describe(strokes):
            text = ''.join(t for t,_ in ocr(255-paint(strokes)))
            return dict(ocr=text, strokes=[s.tolist() for s in strokes])
        entries.append(dict(char=c, page=r['page'], source=key, sample=r['sample'],
                            original=r['points'], previous=before[c], free=describe(free_ink),
                            guided=describe(guided_ink)))
    dest = root/uuid4().hex
    dest.mkdir()
    save(dest/'flow.json',dict(writer=writer, runs=[free,personal,previous],
         origin='generated', review='pending', blind=False, selected=selected, entries=entries))
    print(dest, flush=True)


if __name__ == '__main__':
    run(*sys.argv[1:])
