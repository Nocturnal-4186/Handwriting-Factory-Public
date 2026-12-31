"""Local SDT adaptation. Only development examples can affect model selection."""
import json
import random
import re
from uuid import uuid4

import numpy as np
import torch

from .factory import checked, folder, read, save
from .scan49 import red
from .sdt_samples import sha, path_centers, raster, coverage
from .sdt_trial import (index_data, select, DIGEST, DEVICE, load, bank, batch,
                        train_step, sequence)
from .study45 import source
from .transfer410 import fresh_reference


def load_json(directory, name):
    return json.loads(read(checked(directory)/name, 32000000))


def history(parent, cfg):
    old = checked(parent/'eval45')
    if not re.fullmatch('[a-f0-9]{32}', cfg['study']):
        raise ValueError('invalid study')
    raw = read(checked(old/cfg['study'])/'manifest.json', 2000000)
    if sha(raw) != cfg['study_sha256']:
        raise ValueError('study changed')
    rows = json.loads(raw)['samples']
    seen = set(cfg['test']+cfg['dev']) | {r['char'] for r in rows}
    seen.update(c for _, c in load_json(parent/'eval42', 'selection.json'))
    for record in load_json(parent/'eval44', 'reference-test.json'):
        seen.update(record['metrics'])
    seen.update(load_json(parent/'eval47', 'holdout.json'))
    seen.update(load_json(parent/'eval410', 'holdout.json'))
    strokes = {(r['page'], k) for r in rows for k in r['paths']}
    for r in load_json(parent/'eval49', 'accepted.json'):
        seen.add(r['char'])
        strokes.update((int(r['line'].split('-')[0]), k) for k in r['paths'])
    for examples in load_json(parent/'eval410', 'holdout.json').values():
        strokes.update((pg, k) for pg, keys in examples for k in keys)
    for f in checked(parent/'eval46').glob('*/results.json'):
        seen.update(load_json(f.parent, f.name)['personal_outputs'])
    return seen, strokes


def validate(groups, seen, used, table):
    seen, used = set(seen), set(used)
    for role in ('train', 'dev', 'blind'):
        chars = set()
        for c, page, keys in groups[role]:
            if not re.fullmatch('[一-鿿]', c) or c not in table or type(page) != int or page < 1:
                raise ValueError(('invalid source', c, page))
            if role != 'train' and c in seen:
                raise ValueError(('seen', c))
            if not keys or any(type(k) != int or k < 0 for k in keys) or keys != sorted(set(keys)):
                raise ValueError('stroke order')
            ids = {(page, k) for k in keys}
            if used & ids:
                raise ValueError(('reused path', c, page))
            used.update(ids)
            chars.add(c)
        if not chars:
            raise ValueError('empty split')
        seen.update(chars)


def setup(writer, split_file='split.json', *, archive=False):
    if not re.fullmatch(r'split(?:-[a-z0-9]+)?\.json', split_file):
        raise ValueError('bad split name')
    prior, rows, cfg, table = index_data(writer, archive=archive)
    work = folder(prior.parent, 'eval411')
    groups = load_json(work, split_file)
    seen, used = history(prior.parent, cfg)
    seen.update(r['char'] for r in rows)
    used.update((r['page'], k) for r in rows for k in r['paths'])
    seen.update(groups['previous'])
    validate(groups, seen, used, table)
    base = select(rows)
    pages = {r['page'] for r in base} | {r[1] for r in groups['train']+groups['dev']}
    if pages.intersection(r[1] for r in groups['blind']):
        raise ValueError('blind page reused')
    trial = groups['trial']
    if not re.fullmatch('[a-f0-9]{32}', trial):
        raise ValueError('invalid model')
    directory = checked(prior/trial)
    train = load_json(directory, 'training.json')
    if (train['writer'] != writer or train['base'] != DIGEST or
            train['samples'] != [r['key'] for r in base]):
        raise ValueError('wrong base training')
    return work, groups, base, table, directory, train['groups']


def extracts(doc, entries):
    result = []
    last = None
    for c, pg, keys in sorted(entries, key=lambda r: r[1]):
        if pg != last:
            paths = {s['seqno']: s for s in doc[pg-1].get_cdrawings() if red(s)}
            last = pg
        parts = [path_centers(paths[k]) for k in keys]
        img = fresh_reference(doc, pg, keys)
        score = coverage(img, raster(parts))
        if score < .84 or min(map(len, parts)) < 1:
            raise ValueError(('incomplete', c, pg, score))
        result.append(dict(char=c, page=pg, paths=keys, score=score,
                           points=[a.tolist() for a in parts], sample=img.tolist(),
                           key=sha(img.tobytes())))
    return result


def digest(data):
    return sha(json.dumps(data, sort_keys=True).encode())


def fit(writer, split_file='split.json'):
    torch.set_num_threads(4)
    torch.manual_seed(411)
    work, split, base, table, directory, _ = setup(writer, split_file)
    with source(writer)[1] as doc:
        extra = extracts(doc, split['train'])
        dev = extracts(doc, split['dev'])
    rows = base + extra
    if {r['key'] for r in rows} & {r['key'] for r in dev}:
        raise ValueError('duplicate crop')
    dest = folder(work, uuid4().hex)
    print(dest, len(rows), len(set(r['char'] for r in rows)), len(dev), flush=True)
    print('sequence lengths', np.percentile([len(sequence(r['points'])) for r in rows], [0,50,100]))
    save(dest/'data.json', dict(extra=extra, dev=dev))
    losses, hashes = adapt(dest, rows, table, (12, 24, 36, 48, 60, 72))
    save(dest/'training.json', dict(writer=writer, base=DIGEST, split=digest(split), split_file=split_file,
         samples=[r['key'] for r in rows], data=sha((dest/'data.json').read_bytes()),
         hashes=hashes, losses=losses, lift_target='down-up-end', sequence_format=2))
    return dest


def adapt(dest, rows, table, checkpoints, *, single_end=False, lift_weight=3.):
    model = load()
    model.requires_grad_(False)
    for mod in [model.gly_decoder.layers[-1], model.wri_decoder.layers[-1], model.EmbtoSeq]:
        mod.requires_grad_(True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-5)
    rng = random.Random(411)
    style = bank(rows, '1.5')
    content = batch([table[r['char']] for r in rows])
    losses, hashes = [], {}
    for step in range(1, max(checkpoints)+1):
        losses.append(train_step(model, opt, rows, style, content, rng, single_end=single_end,
                                 lift_weight=lift_weight))
        if step in checkpoints:
            file = dest/f'step{step}.pt'
            with file.open('xb') as stream:
                torch.save({n: p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad}, stream)
            hashes[str(step)] = sha(file.read_bytes())
            print(step, np.mean(losses[-12:]), flush=True)
    return losses, hashes


if __name__ == '__main__':
    import sys
    fit(*sys.argv[1:])
