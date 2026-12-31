"""Generate comparable SDT banks without loading evaluation images."""
import torch

from .factory import save
from .pool411 import candidates, schedules
from .sdt_trial import fixed_groups
from .study412 import STEPS, digest, inputs, load_json

FAMILIES = ('prior', 'adapted')


def training(dest, meta, rows):
    train = load_json(dest, 'training.json')
    if (train['manifest'] != digest(meta) or train['writer'] != meta['writer']
            or train['samples'] != [r['key'] for r in rows]):
        raise ValueError('training inputs changed')
    return train


def generate(writer, trial, role):
    torch.set_num_threads(4)
    dest, meta, prior, rows = inputs(writer, trial)
    train = training(dest, meta, rows)
    old, _, base, table, root, groups, data, dev, previous = prior
    if role == 'blind':
        lock = load_json(dest, 'lock.json')
        if lock['training'] != digest(train):
            raise ValueError('training changed')
        locked = digest(lock)
        chars = ''.join(dict.fromkeys(r[0] for r in meta['plan']['blind']))
    elif role == 'dev':
        locked = None
        refs = load_json(dest, 'dev.json')['rows']
        if digest(refs) != meta['dev']:
            raise ValueError('development data changed')
        chars = ''.join(dict.fromkeys(r['char'] for r in refs))
    else:
        raise ValueError('bad role')
    if set(chars) & {r['char'] for r in rows}:
        raise ValueError('training character')
    previous_sources = schedules(root, base, groups, old, data, previous)
    grid = [(step, [-1.4, -.6, .2, 1., 1.8]) for step in STEPS]
    current = [('adapted', grid, dest, rows, fixed_groups(rows, 3), train['hashes'])]
    for family, sources in [('adapted', current), ('prior', previous_sources)]:
        name = f'{role}-{family}.json'
        if (dest/name).exists():
            read_bank(dest, train, role, family, chars, locked)
            continue
        results, hashes = candidates(chars, table, sources)
        if family == 'prior' and hashes != meta['previous_hashes']:
            raise ValueError('previous weights changed')
        save(dest/name, dict(writer=writer, origin='generated', review='pending',
            training=digest(train), lock=locked, hashes=hashes, role=role, family=family,
            results=results))


def read_bank(dest, train, role, family, chars, lock):
    bank = load_json(dest, f'{role}-{family}.json')
    if (bank['writer'] != train['writer'] or bank['training'] != digest(train)
            or bank['lock'] != lock or bank['origin'] != 'generated'
            or bank['role'] != role or bank['family'] != family
            or set(bank['results']) != set(chars)):
        raise ValueError('wrong generation')
    return bank


if __name__ == '__main__':
    import sys
    generate(*sys.argv[1:])
