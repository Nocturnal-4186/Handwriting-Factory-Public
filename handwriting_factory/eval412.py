"""Freeze cross-character selection before any evaluation generation or scoring."""
import sys
import numpy as np

from .factory import save
from .motion412 import features, measured, score
from .pen411 import average, learn, packed, predict, prepare
from .pool412 import FAMILIES, read_bank, training
from .rank412 import WEIGHTS, cross_validate, decisions, fit_ranker, targets
from .study412 import digest, inputs, load_json, source, extracts, verify_crops


def pools(dest, train, chars, role, lock=None):
    banks = {name:read_bank(dest, train, role, name, chars, lock) for name in FAMILIES}
    combined = {c:sum((banks[name]['results'][c] for name in FAMILIES), []) for c in chars}
    return banks['prior']['results'], combined, {k:digest(v) for k,v in banks.items()}


def previous(prior, pool):
    path, _, _, table, _, _, rows, _, train = prior
    lock = load_json(path, 'lock.json')
    if (lock['writer'] != train['writer'] or lock['training'] != digest(train)
            or lock['dev'] != digest(load_json(path, 'dev-pool.json'))):
        raise ValueError('wrong previous selection')
    items = predict(prepare(pool, learn(rows, table), table), lock['selected']['setting'])
    return {c:measured(v) for c,v in items.items()}


def development(dest, meta, train, table, rows):
    refs = load_json(dest, 'dev.json')['rows']
    if digest(refs) != meta['dev']:
        raise ValueError('development inputs changed')
    chars = list(dict.fromkeys(r['char'] for r in refs))
    old, combined, hashes = pools(dest, train, chars, 'dev')
    groups = features(combined, rows, table)
    labels = targets(groups, refs)
    return old, refs, groups, labels, hashes


def select(writer, trial):
    dest, meta, prior, rows = inputs(writer, trial)
    train = training(dest, meta, rows)
    old, refs, groups, labels, hashes = development(dest, meta, train, prior[3], rows)
    old_scores = score(previous(prior, old), refs)
    base = average(old_scores)
    folds, choices, trials = cross_validate(groups, labels)
    # Prefer settings that retain recognition and do not degrade both pen and
    # ink connectivity. Always keep the historical output for comparison.
    passing = [t for t in trials if t['means'][0] >= base[0]
               and (t['means'][2] <= base[2] or t['means'][9] <= base[9])]
    selected = max(passing or trials, key=lambda t:t['score'])
    print('prior', np.round(base, 4), base @ WEIGHTS, flush=True)
    for record in trials:
        print(record['setting'], np.round(record['means'], 4), record['score'], flush=True)
    print('selected', selected['setting'], flush=True)
    save(dest/'lock.json', dict(writer=writer, training=digest(train), development=hashes,
         weights=WEIGHTS.tolist(), folds=folds, choices=choices, prior=old_scores,
         trials=trials, selected=selected, passed=bool(passing)))


def freeze(writer, trial):
    dest, meta, prior, rows = inputs(writer, trial)
    train = training(dest, meta, rows)
    lock = load_json(dest, 'lock.json')
    if (lock['writer'] != writer or lock['training'] != digest(train)
            or lock['weights'] != WEIGHTS.tolist()):
        raise ValueError('changed model selection')
    _, _, groups, labels, hashes = development(dest, meta, train, prior[3], rows)
    if hashes != lock['development']:
        raise ValueError('changed development bank')
    model = fit_ranker(groups, labels, sorted(groups))
    chars = list(dict.fromkeys(r[0] for r in meta['plan']['blind']))
    if set(groups) & set(chars):
        raise ValueError('target used for development')
    old, combined, hashes = pools(dest, train, chars, 'blind', digest(lock))
    options = features(combined, rows, prior[3])
    choice = decisions(options, model)
    def pick(setting):
        return {c:options[c][0][choice[c][setting]] for c in chars}
    versions = dict(prior=previous(prior, old), habit=pick('habit'),
                    selected=pick(lock['selected']['setting']))
    save(dest/'predictions.json', dict(writer=writer, origin='generated', review='pending',
         lock=digest(lock), banks=hashes, versions={k:packed(v) for k,v in versions.items()}))


def evaluate(writer, trial):
    dest, meta, prior, rows = inputs(writer, trial)
    pred = load_json(dest, 'predictions.json')
    lock = load_json(dest, 'lock.json')
    if (pred['writer'] != writer or pred['lock'] != digest(lock)
            or pred['origin'] != 'generated' or lock['training'] != digest(training(dest, meta, rows))):
        raise ValueError('changed prediction')
    with source(writer)[1] as doc:
        refs = extracts(doc, meta['plan']['blind'])
    dev = load_json(dest, 'dev.json')['rows']
    if digest(refs) != meta['blind'] or digest(dev) != meta['dev']:
        raise ValueError('evaluation source changed')
    verify_crops(rows, dev, refs)
    scores = {}
    for name, version in pred['versions'].items():
        scores[name] = score({c:measured(v) for c, v in version.items()}, refs)
        print(name, np.round(average(scores[name]), 4), flush=True)
    save(dest/'results.json', dict(writer=writer, origin='generated', review='pending',
         predictions=digest(pred), scores=scores, refs=refs))


if __name__ == '__main__':
    {'select':select, 'freeze':freeze, 'evaluate':evaluate}[sys.argv[1]](*sys.argv[2:])
