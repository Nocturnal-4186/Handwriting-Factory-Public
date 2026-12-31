"""Calibrate on out-of-fold development choices, then freeze before scoring."""
from itertools import product
import sys

import numpy as np

from .brush413 import apply, evaluate, fit_pen, original
from .eval412 import development, features
from .factory import save
from .pen411 import average, packed
from .rank412 import WEIGHTS, decisions, fit_ranker
from .screen45 import engine
from .study413 import context, digest, extracts, load_json, source, verify_crops


def dev_data(base, meta, prior, rows, train, lock):
    _, refs, groups, labels, hashes = development(base, meta, train, prior[3], rows)
    if hashes != lock['development']:
        raise ValueError('wrong development bank')
    return refs, groups, labels


def utility(m):
    return float(m[:11] @ WEIGHTS - .00055*m[11] - .25*m[12])


def select(writer, trial):
    dest, manifest, *args = context(writer, trial)
    _, _, _, rows, _, lock = args
    dev, groups, _ = dev_data(*args)
    picks = {c:d[lock['selected']['setting']] for c,d in lock['choices'].items()}
    pen, ocr = fit_pen(rows), engine()
    before = {c:original(group[0][picks[c]], ocr) for c,group in groups.items()}
    baseline = average(evaluate(before, dev))
    print('before', np.round(baseline, 4), flush=True)
    cache, trials = {}, []
    for setting in product([0., .16, .32], [1., .90, .82], [0., -.08], [.68, .84, 1.]):
        items = apply(groups, picks, pen, ocr, setting, cache)
        means = average(evaluate(items, dev))
        passed = bool(means[0] >= baseline[0] and means[1] >= baseline[1]-.025
                      and means[2] <= baseline[2] and means[11] <= baseline[11])
        row = dict(setting=setting, means=means.tolist(), score=utility(means),
                   passed=passed, fallback=sum(v['fallback'] for v in items.values()))
        trials.append(row)
        print(setting, np.round(means[[1,2,4,6,11,12]], 4), passed, flush=True)
    passing = [t for t in trials if t['passed']]
    if not passing:
        raise ValueError('no acceptable settings')
    selected = max(passing, key=lambda t:t['score'])
    print(selected, flush=True)
    save(dest/'lock.json', dict(writer=writer, manifest=digest(manifest), trials=trials,
         selected=selected, baseline=baseline.tolist(), baseline_score=utility(baseline)))


def banks(dest, manifest):
    chars = list(dict.fromkeys(c for c, _, _ in manifest['plan']['blind']))
    combined = {c:[] for c in chars}
    hashes = {}
    for family in ('prior', 'adapted'):
        bank = load_json(dest, family+'.json')
        if (bank['writer'] != manifest['writer'] or bank['manifest'] != digest(manifest)
                or bank['origin'] != 'generated' or bank['family'] != family
                or set(bank['results']) != set(chars)):
            raise ValueError('wrong bank')
        hashes[family] = digest(bank)
        for c in chars:
            combined[c].extend(bank['results'][c])
    return combined, hashes


def freeze(writer, trial):
    dest, manifest, *args = context(writer, trial)
    _, _, prior, rows, _, old = args
    lock = load_json(dest, 'lock.json')
    if lock['manifest'] != digest(manifest) or lock['writer'] != writer:
        raise ValueError('wrong calibration')
    pool, hashes = banks(dest, manifest)
    _, groups, labels = dev_data(*args)
    if set(pool) & (set(groups) | {r['char'] for r in rows}):
        raise ValueError('overlap')
    model = fit_ranker(groups, labels, sorted(groups))
    opts = features(pool, rows, prior[3])
    picks = {c:d[old['selected']['setting']] for c,d in decisions(opts, model).items()}
    pen, ocr = fit_pen(rows), engine()
    strength, scale, shear, gain = lock['selected']['setting']
    versions = dict(prior={c:original(g[0][picks[c]], ocr) for c,g in opts.items()})
    for name, setting in [('width', [0.,1.,0.,gain]), ('shape', [0.,scale,shear,gain]),
                          ('selected', [strength,scale,shear,gain])]:
        versions[name] = apply(opts, picks, pen, ocr, setting, {})
    # Same final trajectories at the old width, with no further OCR filtering.
    versions['fixed'] = {c:original(v, ocr) for c,v in versions['selected'].items()}
    saved = {k:{c:dict(v, image=items[c]['img'].tolist(), fallback=items[c]['fallback'])
                for c,v in packed(items).items()} for k,items in versions.items()}
    save(dest/'predictions.json', dict(writer=writer, lock=digest(lock), banks=hashes,
         origin='generated', review='pending', versions=saved))


def unpack(items):
    from .motion412 import measured
    return {c:dict(measured(v), img=np.asarray(v['image'], np.uint8)) for c,v in items.items()}


def score(writer, trial):
    dest, manifest, base, _, _, rows, _, _ = context(writer, trial)
    lock = load_json(dest, 'lock.json')
    pred = load_json(dest, 'predictions.json')
    if (pred['lock'] != digest(lock) or lock['manifest'] != digest(manifest)
            or pred['writer'] != writer or pred['origin'] != 'generated'
            or pred['banks'] != banks(dest, manifest)[1]):
        raise ValueError('prediction mismatch')
    with source(writer)[1] as doc:
        refs = extracts(doc, manifest['plan']['blind'])
    if digest(refs) != manifest['blind']:
        raise ValueError('changed evaluation set')
    verify_crops(rows, load_json(base, 'dev.json')['rows'], refs)
    scores = {}
    for name, items in pred['versions'].items():
        scores[name] = evaluate(unpack(items), refs)
        print(name, np.round(average(scores[name]), 4), flush=True)
    save(dest/'results.json', dict(writer=writer, origin='generated', review='pending',
         predictions=digest(pred), refs=refs, scores=scores))


if __name__ == '__main__':
    {'select':select, 'freeze':freeze, 'score':score}[sys.argv[1]](*sys.argv[2:])
