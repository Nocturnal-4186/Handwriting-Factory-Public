"""Build unscored candidate banks from content images and training examples."""
import re
from collections import defaultdict

import torch

from .factory import checked, save
from .sdt_trial import DIGEST, DEVICE, bank, batch, load, infer, fixed_groups, engine
from .study411 import setup, load_json, digest, sha, source


def context(writer, trial, *, archive=False):
    if not re.fullmatch('[a-f0-9]{32}', trial):
        raise ValueError('invalid id')
    root, doc = source(writer)
    doc.close()
    dest = checked(checked(root.parent/'eval411')/trial)
    train = load_json(dest, 'training.json')
    work, split, base, table, directory, groups = setup(
        writer, train.get('split_file','split.json'), archive=archive)
    data = load_json(dest, 'data.json')
    rows = base + data['extra']
    if (train['writer'] != writer or train['base'] != DIGEST or
            train['split'] != digest(split) or train['samples'] != [r['key'] for r in rows]
            or train['data'] != sha(checked(dest/'data.json').read_bytes())):
        raise ValueError('training inputs changed')
    return dest, split, base, table, directory, groups, rows, data['dev'], train


def generate(writer, trial, role):
    torch.set_num_threads(4)
    dest, split, base, table, directory, groups, rows, _, train = context(writer, trial)
    if role not in ('dev','blind') or (dest/f'{role}-pool.json').exists():
        raise ValueError('invalid split or already generated')
    lock = None
    if role == 'blind':
        lock = digest(load_json(dest, 'lock.json'))
    chars = ''.join(dict.fromkeys(r[0] for r in split[role]))
    print(role, len(chars), flush=True)
    sources = schedules(directory, base, groups, dest, rows, train)
    results, hashes = candidates(chars, table, sources)
    save(dest/f'{role}-pool.json', dict(writer=writer, origin='generated', review='pending',
         lock=lock, hashes=hashes, training=digest(train), results=results))


def schedules(directory, base, groups, dest, rows, train):
    old = [(6,[2.,2.6]),(12,[1.7,2.3,2.6]),(18,[1.3,2.3]),(24,[1.3,2.]),(30,[1.,1.7])]
    new = [(12,[1.4,2.2]),(24,[1.,1.8,2.4]),(36,[.7,1.5,2.2]),
           (48,[.5,1.3,2.]),(60,[.5,1.3,2.]),(72,[.5,1.3,2.])]
    return [('old', old, directory, base, groups, None),
            ('new', new, dest, rows, fixed_groups(rows,3), train['hashes'])]


def candidates(chars, table, sources):
    model, ocr = load(), engine()
    results = defaultdict(list)
    hashes = {}
    for family, schedule, root, examples, refs, expected in sources:
        style = bank(examples, '1.5')
        for step,biases in schedule:
            file = checked(root/f'step{step}.pt')
            value = sha(file.read_bytes())
            if expected is not None and value != expected[str(step)]:
                raise ValueError('changed checkpoint')
            hashes[f'{family}-{step}'] = value
            state = torch.load(file, map_location=DEVICE, weights_only=True)
            if model.load_state_dict(state, strict=False).unexpected_keys:
                raise ValueError('unknown parameters')
            for bias in biases:
                model.lift_bias = bias
                hits = 0
                for i in range(0,len(chars),24):
                    subset = chars[i:i+24]
                    content = batch([table[c] for c in subset])
                    best = infer(model,style,refs,content,subset,ocr)
                    for c,r in best.items():
                        hits += int(c == r['ocr'])
                        del r['img']
                        results[c].append(dict(r, family=family, step=step, bias=bias))
                print(family, step, bias, hits, flush=True)
    return results, hashes


if __name__ == '__main__':
    import sys
    generate(*sys.argv[1:])
