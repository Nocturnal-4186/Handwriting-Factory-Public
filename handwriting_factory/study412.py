"""Preflight, then fit a local pen model. Keep evaluation pixels out of training."""
import re
from uuid import uuid4

import numpy as np
import torch

from .factory import checked, folder, save
from .pool411 import context
from .sdt_samples import sha
from .sdt_trial import DIGEST, index_data, sequence
from .study411 import adapt, digest, extracts, history, load_json, source, validate

STEPS = (12, 24, 48, 72, 96, 120)


def reviewed_rows(parent, writer, trial):
    if not re.fullmatch('[a-f0-9]{32}', trial):
        raise ValueError('bad review id')
    path = checked(parent/trial)
    report = load_json(path, 'results.json')
    review = load_json(path, 'exclude-review.json')
    if report['writer'] != writer or report['origin'] != 'generated' or digest(report) != review['results']:
        raise ValueError('unverified review')
    return [r for i, r in enumerate(report['refs']) if str(i) not in review['omit']]


def historical(parent, writer):
    _, rows, cfg, _ = index_data(writer, archive=True)
    seen, used = history(parent, cfg)
    seen.update(r['char'] for r in rows)
    used.update((r['page'], k) for r in rows for k in r['paths'])
    pages = {p for p, _ in used}
    for file in checked(parent/'eval411').glob('split*.json'):
        split = load_json(file.parent, file.name)
        seen.update(split['previous'])
        for role in ('train', 'dev', 'blind'):
            for c, p, keys in split[role]:
                seen.add(c)
                pages.add(p)
                used.update((p, k) for k in keys)
    manifests = list(checked(parent/'eval412').glob('*/manifest.json'))
    if (parent/'eval413').exists():
        manifests.extend(checked(parent/'eval413').glob('*/manifest.json'))
    for file in manifests:
        manifest = load_json(file.parent, file.name)
        for role in ('train', 'blind'):
            for c, p, keys in manifest['plan'][role]:
                seen.add(c)
                pages.add(p)
                used.update((p, k) for k in keys)
    if (parent/'eval414').exists():
        for file in checked(parent/'eval414').glob('*/confirmed.json'):
            seen.update(r['char'] for r in load_json(file.parent,file.name)['decisions']
                        if r['action']=='confirm')
        for file in checked(parent/'eval414').glob('*/reviews/*.json'):
            seen.update(r['char'] for r in load_json(file.parent,file.name)['decisions']
                        if r['action']=='confirm')
    return seen, used, pages


def check_split(plan, train, dev, prior, table):
    seen, used, pages = prior
    training = {r['char'] for r in train} | {r[0] for r in plan['train']}
    development = {r['char'] for r in dev}
    if training & development:
        raise ValueError('training character in development')
    blocked = pages | {r['page'] for r in train+dev} | {r[1] for r in plan['train']}
    if blocked.intersection(r[1] for r in plan['blind']):
        raise ValueError('held-out page already used')
    # Development sources are historical. Validate their membership separately.
    if not development or not development <= seen:
        raise ValueError('unexpected development character')
    groups = dict(train=plan['train'], blind=plan['blind'],
                  dev=[[r['char'], r['page'], r['paths']] for r in dev])
    dev_ids = {(p, k) for _, p, keys in groups['dev'] for k in keys}
    if not dev_ids <= used:
        raise ValueError('unknown development paths')
    validate(groups, (seen - development) | training, used - dev_ids, table)


def pixel_key(row):
    # Historical keys may refer to the source crop at a different resolution.
    return sha(np.asarray(row['sample'], np.uint8).tobytes())


def verify_crops(*groups):
    used = set()
    for rows in groups:
        keys = {pixel_key(r) for r in rows}
        if keys & used or len(keys) != len(rows):
            raise ValueError('repeated crop')
        used.update(keys)


def preflight(writer):
    root, doc = source(writer)
    doc.close()
    work = folder(root.parent, 'eval412')
    plan = load_json(work, 'plan.json')
    if plan['writer'] != writer:
        raise ValueError('wrong writer')
    prior, _, _, table, _, _, original, dev, train = context(writer, plan['prior'])
    for trial in plan['reviews']:
        dev.extend(reviewed_rows(prior.parent, writer, trial))
    check_split(plan, original, dev, historical(root.parent, writer), table)
    with source(writer)[1] as doc:
        extra = extracts(doc, plan['train'])
        blind = extracts(doc, plan['blind'])
    if min(r['score'] for r in extra + blind) < .87:
        raise ValueError('inspect trace and source boundaries')
    verify_crops(original, extra, dev, blind)
    for r in original + extra:
        sequence(r['points'])
    dest = folder(work, uuid4().hex)
    save(dest/'extra.json', dict(rows=extra))
    save(dest/'dev.json', dict(rows=dev))
    manifest = dict(writer=writer, base=DIGEST, plan=plan, prior=digest(train),
                    original=digest(original), extra=digest(extra), dev=digest(dev),
                    blind=digest(blind), previous_lock=digest(load_json(prior, 'lock.json')),
                    previous_hashes=load_json(prior, 'dev-pool.json')['hashes'])
    save(dest/'manifest.json', manifest)
    print(dest, flush=True)
    for group in [original+extra, dev, blind]:
        print(len(group), len({r['char'] for r in group}), flush=True)
    return dest.name


def workspace(writer, trial):
    if not re.fullmatch('[a-f0-9]{32}', trial):
        raise ValueError('bad trial')
    root, doc = source(writer)
    doc.close()
    dest = checked(checked(root.parent/'eval412')/trial)
    meta = load_json(dest, 'manifest.json')
    if meta['writer'] != writer or meta['base'] != DIGEST or meta['plan']['writer'] != writer:
        raise ValueError('source mismatch')
    return dest, meta


def inputs(writer, trial, *, archive=False):
    dest, meta = workspace(writer, trial)
    prior = context(writer, meta['plan']['prior'], archive=archive)
    extra = load_json(dest, 'extra.json')['rows']
    if (meta['prior'] != digest(prior[-1]) or meta['original'] != digest(prior[6])
            or meta['extra'] != digest(extra)
            or meta['previous_lock'] != digest(load_json(prior[0], 'lock.json'))):
        raise ValueError('source changed')
    return dest, meta, prior, prior[6]+extra


def fit(writer, trial):
    torch.set_num_threads(4)
    torch.manual_seed(411)
    dest, meta, prior, rows = inputs(writer, trial)
    losses, hashes = adapt(dest, rows, prior[3], STEPS, single_end=True)
    save(dest/'training.json', dict(writer=writer, manifest=digest(meta), hashes=hashes,
         lift_target='down-up-end', sequence_format=2, single_end=True,
         samples=[r['key'] for r in rows], losses=losses))


if __name__ == '__main__':
    import sys
    fit(sys.argv[1], preflight(sys.argv[1]))
