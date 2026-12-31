"""Learn writing economy and pen transitions from the writer's training set."""
from collections import defaultdict

import cv2 as cv
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from .audit47 import metrics
from .ink48 import dense, unit
from .sdt_ensemble import choose
from .sdt_samples import coverage, raster
from .sdt_trial import connected
from .pool411 import context
from .study411 import digest, load_json, save, source, extracts


def shape(img):
    mask = img < 180
    y,x = np.where(mask)
    out = [mask.sum()/100., np.ptp(x)/max(1,np.ptp(y)), connected(img)]
    for m in (mask, mask.T):
        counts = (np.diff(m.astype(int),axis=1)>0).sum(1)
        out.extend([counts.max(), counts.mean(), counts.std()])
        out.extend([part.mean() for part in np.array_split(m,4)])
    return out


def habit(paths):
    ps = dense(paths)
    total = np.vstack(ps)
    lengths = np.array([len(p)-1 for p in ps])
    directions = np.vstack([unit(np.diff(p,axis=0)) for p in ps])
    angles = np.arctan2(directions[:,1],directions[:,0])
    hist = np.histogram(angles,bins=12,range=(-np.pi,np.pi))[0]/len(angles)
    # Keep both end points of each pen lift, including its relative position.
    lifts = np.zeros((2,3,3))
    for a,b in zip(ps, ps[1:]):
        for k,point in enumerate([a[-1],b[0]]):
            x,y = np.clip((point*3/64).astype(int),0,2)
            lifts[k,y,x] += 1
    corners = sum(len(cv.approxPolyDP(p.astype('f'),1.8,False))-1 for p in ps)
    ratios = np.ptp(total,axis=0)
    return np.r_[len(ps), lengths.max()/lengths.sum(), lengths.sum()/54,
                 corners, ratios[0]/max(1,ratios[1]), connected(raster(ps,2.4)),
                 hist, lifts.ravel()/max(1,len(ps)-1)]


def learn(rows, table):
    by_char = defaultdict(list)
    for r in rows:
        by_char[r['char']].append(habit(r['points']))
    # Equal weight per character so repeated notes do not dominate a feature.
    y = np.array([np.median(a,axis=0) for a in by_char.values()])
    scale = np.maximum(y.std(0), .08)
    net = ExtraTreesRegressor(n_estimators=128, min_samples_leaf=4, random_state=411)
    net.fit([shape(table[c]) for c in by_char], y/scale)
    return net, scale


def penalty(h, target, scale):
    diff = np.minimum(3, np.abs(h/scale-target))
    return [diff[:2].mean(), diff[2:5].mean(), diff[5],
            diff[6:18].mean(), diff[18:].mean()]


def prepare(pool, model, table):
    net, scale = model
    expected = net.predict([shape(table[c]) for c in pool])
    prepared = {}
    for (c, candidates), target in zip(pool.items(), expected):
        candidates = [dict(v) for v in candidates]
        for v in candidates:
            v['img'] = raster(list(map(np.array,v['paths'])), 2.4)
            v['habit'] = habit(v['paths'])
            v['cost'] = penalty(v['habit'], target, scale)
        old = [v for v in candidates if v['family']=='old']
        new = [v for v in candidates if v['family']=='new']
        baseline = choose(old, [])
        fresh = choose(new, [])
        valid = [v for v in candidates if v['confidence']>=.75]
        valid = valid or [v for v in candidates if v['confidence']>0] or candidates
        for v in valid:
            v['agreement'] = np.mean([coverage(v['img'], w['img']) for w in valid])
        prepared[c] = (baseline, fresh, valid)
    return prepared


def predict(prepared, setting):
    if setting == 'baseline':
        return {c:t[0] for c,t in prepared.items()}
    if setting == 'expanded':
        return {c:t[1] for c,t in prepared.items()}
    mix, strength, weights = setting
    def rank(v):
        return (v['agreement'] + .4*v['confidence'] + mix*(v['family']=='new')
                - strength*np.dot(weights,v['cost']))
    return {c:max(t[2],key=rank) for c,t in prepared.items()}


def compare(candidate, ref):
    h, t = candidate['habit'], habit(ref['points'])
    a,b,d = metrics(candidate['img'], np.asarray(ref['sample'], np.uint8))
    return np.r_[float(candidate['ocr']==ref['char']), a,b,d,
                 abs(h[0]-t[0]), abs(h[1]-t[1]), abs(h[2]-t[2]),
                 .5*abs(h[6:18]-t[6:18]).sum(), .25*abs(h[18:]-t[18:]).sum()]


def evaluate(items, refs):
    scores = {}
    for c,v in items.items():
        scores[c] = np.mean([compare(v,r) for r in refs if r['char']==c],axis=0).tolist()
    return scores


def average(scores):
    return np.mean(list(scores.values()),axis=0)


def utility(means):
    correct, cover, gap, density, lifts, longest, length, angle, location = means
    return float(1.5*correct+cover-.32*gap-.35*density-.045*lifts-.2*longest
                 -.03*length-.18*angle-.12*location)


def stages():
    yield 'base', ['baseline']
    yield 'adapt', ['expanded']
    for name,weights in [
            ('simplify',[.45,.55,0,0,0]),
            ('join',[.25,.15,.25,0,.35]),
            ('motion',[.2,.2,.15,.25,.2])]:
        yield name, [[mix,strength,weights] for mix in (0,.035,.075)
                     for strength in (.05,.12,.24,.42)]


def packed(items):
    return {c:{key:v[key] for key in ('paths','step','bias','ocr','confidence','family')}
            for c,v in items.items()}


def run(writer, trial, role):
    dest, split, _, table, _, _, rows, dev, train = context(writer, trial)
    if role not in ('dev','blind'):
        raise ValueError('unknown split')
    bank = load_json(dest, role+'-pool.json')
    if (bank['writer']!=writer or bank['origin']!='generated' or
            bank['training']!=digest(train) or set(bank['results'])!={r[0] for r in split[role]}):
        raise ValueError('wrong generation')
    model = learn(rows, table)
    prepared = prepare(bank['results'], model, table)
    if role=='dev':
        results = []
        for name,settings in stages():
            for setting in settings:
                items = predict(prepared,setting)
                means = average(evaluate(items, dev))
                results.append(dict(stage=name,setting=setting,means=means.tolist(),score=utility(means)))
            best = max((v for v in results if v['stage']==name),key=lambda v:v['score'])
            print(name,best['setting'],np.round(best['means'],4),best['score'])
        best = max(results,key=lambda v:v['score'])
        print('selected',best)
        save(dest/'lock.json',dict(writer=writer,training=digest(train), dev=digest(bank),
             trials=results, selected=best))
        return
    lock = load_json(dest,'lock.json')
    if (digest(lock)!=bank['lock'] or lock['training']!=digest(train) or
            lock['writer']!=writer or digest(load_json(dest,'dev-pool.json'))!=lock['dev']):
        raise ValueError('selection changed')
    versions = {'base':predict(prepared,'baseline'),
                'selected':predict(prepared,lock['selected']['setting'])}
    frozen = {k:packed(v) for k,v in versions.items()}
    save(dest/'predictions.json',dict(writer=writer, origin='generated', review='pending',
         lock=digest(lock), pool=digest(bank), versions=frozen))
    with source(writer)[1] as doc:
        refs = extracts(doc, split['blind'])
    if {r['key'] for r in rows+dev} & {r['key'] for r in refs}:
        raise ValueError('duplicate crop')
    scores = {k:evaluate(v,refs) for k,v in versions.items()}
    for k,v in scores.items():
        print(k,np.round(average(v),4))
    save(dest/'results.json',dict(writer=writer, origin='generated', review='pending',
         predictions=digest(frozen), scores=scores, refs=refs))


if __name__ == '__main__':
    import sys
    run(*sys.argv[1:])
