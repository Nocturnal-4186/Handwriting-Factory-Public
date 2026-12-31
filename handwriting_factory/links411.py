"""Post-blind retest. Fit pen width and short links on training data only."""
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

from .ink48 import dense, features, boundary, measure, prepare, compose, paint, match, engine
from .pen411 import (average, compare, context, digest, evaluate, habit, load_json,
                     predict, learn, utility, save, prepare as prepare_pool)
from .review411 import mask


def fit_links(rows):
    x, y, pairs, labels, widths = [], [], [], [], []
    for r in rows:
        paths = dense(r['points'])
        img = np.asarray(r['sample'], np.uint8)
        ink = np.concatenate([measure(p,img) for p in paths])
        ok = (ink>.45)&(ink<5.5)
        if not ok.any():
            continue
        median = np.median(ink[ok])
        widths.append(median)
        x.extend(np.vstack([features(p) for p in paths])[ok])
        y.extend(np.clip(ink[ok]/median,.48,1.45))
        for a,b in zip(paths,paths[1:]):
            pairs.append(boundary(a,b))
            labels.append(0)
        # Simulate short gaps inside continuous sweeps for positive examples.
        for p in paths:
            for gap in (3,6,9,11):
                for i in range(4,len(p)-gap-4,9):
                    pairs.append(boundary(p[:i+1],p[i+gap:]))
                    labels.append(1)
    pen = ExtraTreesRegressor(n_estimators=64,min_samples_leaf=24,random_state=411).fit(x,y)
    join = ExtraTreesClassifier(n_estimators=80,min_samples_leaf=5,random_state=411,
                                class_weight='balanced').fit(pairs,labels)
    return pen,join,np.zeros((10,2)),float(np.clip(np.median(widths),1.8,2.8))


def original(v):
    return dict(v,img=mask(v),habit=habit(v['paths']),links=0)


def apply_one(c, v, prep, setting, ocr):
    if not setting:
        return original(v)
    scale,threshold,contrast = setting
    strokes,links = compose((*prep[:-1],prep[-1]*scale),(0,threshold,contrast))
    img = paint(strokes)
    if not match(ocr,img,c):
        return dict(original(v),reverted=True)
    paths = [s[:,:2] for s in strokes]
    return dict(img=img, ocr=c, habit=habit(paths),links=links, strokes=[s.tolist() for s in strokes])


def trial(items, refs, model, settings, ocr):
    prepared = {c:prepare(v['paths'],model) for c,v in items.items()}
    for setting in settings:
        out = {c:apply_one(c,v,prepared[c],setting,ocr) for c,v in items.items()}
        scores = evaluate(out,refs)
        means = average(scores)
        result = dict(setting=setting,means=means.tolist(),
                      links=sum(r['links'] for r in out.values()),
                      reverts=sum(bool(r.get('reverted')) for r in out.values()),
                      score=float(utility(means)-.6*means[2]))
        yield result, scores, out


def run(writer, trial_id):
    dest,_,_,table,_,_,rows,dev,train = context(writer,trial_id)
    locked = load_json(dest,'lock.json')
    bank = load_json(dest,'dev-pool.json')
    if digest(train)!=locked['training'] or digest(bank)!=locked['dev']:
        raise ValueError('development inputs changed')
    model = fit_links(rows)
    ocr = engine()
    dev_out = predict(prepare_pool(bank['results'],learn(rows,table),table),locked['selected']['setting'])
    settings = [None]+[[s,p,t] for s in (.85,1.,1.15) for p in (1.1,.85,.65,.45) for t in (.4,1.)]
    trials = [t for t,_,_ in trial(dev_out,dev,model,settings,ocr)]
    best = max(trials,key=lambda t:t['score'])
    print('width',model[-1], 'initial',trials[0], 'best',best,flush=True)
    save(dest/'links-lock.json',dict(writer=writer,training=digest(train),dev=trials,best=best))
    report, pred = load_json(dest,'results.json'),load_json(dest,'predictions.json')
    if (report['predictions']!=digest(pred['versions']) or pred['lock']!=digest(locked)
            or report['writer']!=writer or pred['writer']!=writer):
        raise ValueError('prediction changed')
    result,scores,out = next(trial(pred['versions']['selected'],report['refs'],model,[best['setting']],ocr))
    print('retest',result)
    record = {c:dict(img=r['img'].tolist(),links=r['links'],reverted=r.get('reverted',False),
                     strokes=r.get('strokes')) for c,r in out.items()}
    save(dest/'links-retest.json',dict(writer=writer,origin='generated',review='pending',
         experiment='retest',selection=digest(locked),result=result,scores=scores,items=record))


if __name__=='__main__':
    import sys
    run(*sys.argv[1:])
