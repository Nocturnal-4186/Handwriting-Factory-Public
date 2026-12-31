"""Reserve fresh pages and generate the same SDT candidate pool for both versions."""
import re
import sys
from uuid import uuid4

import torch

from .factory import checked, folder, save
from .pool411 import candidates, schedules
from .pool412 import training
from .sdt_trial import fixed_groups
from .study412 import (STEPS, digest, extracts, historical, inputs, load_json,
                       source, validate, verify_crops)


def check_fresh(blind, rows, dev, history, table):
    seen, used, pages = history
    blocked = pages | {r['page'] for r in rows+dev}
    if blocked.intersection(p for _, p, _ in blind):
        raise ValueError('reused page')
    markers = [[r['char'], r['page'], r['paths']] for r in rows+dev]
    ids = {(p, k) for _, p, keys in markers for k in keys}
    validate(dict(train=markers[:len(rows)], dev=markers[len(rows):], blind=blind),
             seen - {r['char'] for r in dev}, used - ids, table)


def reserve(writer):
    root, doc = source(writer)
    doc.close()
    work = folder(root.parent, 'eval413')
    plan = load_json(work, 'plan.json')
    if plan['writer'] != writer or plan.get('train'):
        raise ValueError('expected an evaluation-only plan for this writer')
    plan['train'] = []
    base, meta, prior, rows = inputs(writer, plan['prior'])
    dev = load_json(base, 'dev.json')['rows']
    if digest(dev) != meta['dev']:
        raise ValueError('changed development data')
    blind = plan['blind']
    check_fresh(blind, rows, dev, historical(root.parent, writer), prior[3])
    with source(writer)[1] as doc:
        refs = extracts(doc, blind)
    verify_crops(rows, dev, refs)
    if min(r['score'] for r in refs) < .87:
        raise ValueError('check crop boundaries')
    dest = folder(work, uuid4().hex)
    save(dest/'manifest.json', dict(writer=writer, plan=plan, blind=digest(refs),
         training=digest(training(base, meta, rows)), prior_lock=digest(load_json(base, 'lock.json'))))
    print(dest, flush=True)
    return dest.name


def context(writer, trial, *, archive=False):
    if not re.fullmatch('[a-f0-9]{32}', trial):
        raise ValueError('bad trial')
    root, doc = source(writer)
    doc.close()
    dest = checked(checked(root.parent/'eval413')/trial)
    manifest = load_json(dest, 'manifest.json')
    plan = manifest['plan']
    base, meta, prior, rows = inputs(writer, plan['prior'], archive=archive)
    train = training(base, meta, rows)
    lock = load_json(base, 'lock.json')
    if (manifest['writer'] != writer or plan['writer'] != writer or lock['writer'] != writer
            or digest(train) != manifest['training'] or lock['training'] != digest(train)
            or digest(lock) != manifest['prior_lock']):
        raise ValueError('wrong source')
    return dest, manifest, base, meta, prior, rows, train, lock


def generate(writer, trial):
    torch.set_num_threads(4)
    dest, manifest, base, meta, prior, rows, train, _ = context(writer, trial)
    chars = ''.join(dict.fromkeys(c for c, _, _ in manifest['plan']['blind']))
    old, _, original, table, root, groups, data, dev, previous = prior
    if set(chars) & {r['char'] for r in rows+dev}:
        raise ValueError('reused character')
    previous_sources = schedules(root, original, groups, old, data, previous)
    grid = [(step, [-1.4, -.6, .2, 1., 1.8]) for step in STEPS]
    current = [('adapted', grid, base, rows, fixed_groups(rows, 3), train['hashes'])]
    for name, sources in [('prior', previous_sources), ('adapted', current)]:
        path = dest/f'{name}.json'
        if path.exists():
            continue
        results, hashes = candidates(chars, table, sources)
        if name == 'prior' and hashes != meta['previous_hashes']:
            raise ValueError('changed weights')
        save(path, dict(writer=writer, origin='generated', review='pending',
             manifest=digest(manifest), family=name, hashes=hashes, results=results))


if __name__ == '__main__':
    generate(sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else reserve(sys.argv[1]))
