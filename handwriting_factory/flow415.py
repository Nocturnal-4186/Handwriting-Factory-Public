"""Correction recheck. Oversample long sweeps, keep the test glyphs out."""
import sys
from uuid import uuid4

import numpy as np
import torch

from .factory import checked, save
from .ink48 import dense
from .sdt_trial import DEVICE, DIGEST, bank, batch, fixed_groups, load, sha, unpack, sequence
from .sdt_guided import guide
from .intake414 import snapshot
from .sdt_samples import coverage, raster
from .study411 import adapt, digest
from .study414 import dataset


def sweep(paths):
    lengths = np.array([len(p)-1 for p in dense(paths)])
    return float(lengths @ lengths / lengths.sum())


def run(writer, old, new, *, mixed=False):
    torch.set_num_threads(4)
    torch.manual_seed(415)
    root, rows, refs, chars, table = examples(writer, old, new)
    out = root/uuid4().hex
    out.mkdir()
    fast = sorted(rows, key=lambda r: -sweep(r['points']))[:len(rows)//3]
    train = rows + fast * (1 if mixed else 2)
    steps = (12, 36, 60) if mixed else (24, 48, 72)
    plan = dict(writer=writer, snapshot=root.name, base=DIGEST, chars=chars,
                train=[r['source_id'] for r in train], sources=digest(refs),
                role='flow-recheck', blind=False, lift_weight=1.6 if mixed else 1., steps=steps,
                mixed=mixed, biases=(.25,.65,1.,1.45) if mixed else (.85,1.35,1.85,2.35))
    save(out/'plan.json', plan)
    print(out, len(rows), len(fast), flush=True)
    losses, hashes = adapt(out, train, table, steps, single_end=True, lift_weight=plan['lift_weight'])
    save(out/'training.json', dict(plan=digest(plan), hashes=hashes, losses=losses))
    torch.cuda.empty_cache()
    net = load()
    if mixed:
        related = [r for r in rows if r['char'] in set(chars)]
        fast = related + fast
    style = bank(fast, 'raw' if mixed else '1.5')
    content = batch([table[c] for c in chars])
    groups = fixed_groups(fast, 3)
    if mixed and len({r['char'] for r in related}) >= 15:
        groups[0] = fixed_groups(related,1)[0]
    for step in steps:
        file = checked(out/f'step{step}.pt')
        if sha(file.read_bytes()) != hashes[str(step)]:
            raise ValueError('wrong weights')
        weights = torch.load(file, map_location=DEVICE, weights_only=True)
        if net.load_state_dict(weights, strict=False).unexpected_keys:
            raise ValueError('incompatible weights')
        choices = {c: [] for c in chars}
        for bias in plan['biases']:
            net.lift_bias = bias
            for i, group in enumerate(groups):
                styles = style[group].unsqueeze(0).expand(len(chars),-1,-1,-1,-1)
                result = net.inference(styles, content, max_len=120).cpu().numpy()
                for c, pred in zip(chars, result, strict=True):
                    paths = unpack(pred)
                    if paths and pred[:,4].any():
                        choices[c].append(dict(step=step, bias=bias, group=i,
                                               paths=[p.tolist() for p in paths]))
        save(out/f'free{step}.json', dict(plan=digest(plan), origin='generated',
                                          review='pending', choices=choices))
        print('decoded', step, flush=True)


def replace_example(refs, records, raw, old, new):
    previous, = [r for r in refs if r['source_id'] == old]
    record, = [r for r in records if r['id'] == new]
    if record['status'] != 'user' or record['char'] != previous['char'] or any(
            r['source_id'] == new for r in refs):
        raise ValueError('replacement must be confirmed')
    item = dict(raw[new][1], char=record['char'], source_id=new, decision='user', role='recheck')
    return [item if r['source_id'] == old else r for r in refs]


def examples(writer, old, new):
    root, rows, refs, chars, table = dataset(writer)
    current, records, raw = snapshot(writer)
    refs = replace_example(refs, records, raw, old, new)
    if current != root or {r['page'] for r in refs} & {r['page'] for r in rows}:
        raise ValueError('changed inventory or page overlap')
    return root, rows, refs, chars, table


def personal(writer, old, new):
    torch.set_num_threads(4)
    torch.manual_seed(415)
    root, rows, refs, chars, table = examples(writer, old, new)
    out = root/uuid4().hex
    out.mkdir()
    known = rows + [dict(r, role='train') for r in refs]
    fast = sorted(known, key=lambda r: -sweep(r['points']))[:len(known)//3]
    train = known + fast * 2
    print(out, len(known), len(fast), flush=True)
    losses, hashes = adapt(out, train, table, (36,72), single_end=True, lift_weight=1.)
    plan = dict(writer=writer, snapshot=root.name, base=DIGEST,
                train=[r['source_id'] for r in train], sources=digest(refs),
                losses=losses, hashes=hashes, role='known-only', lift_weight=1.)
    save(out/'training.json', plan)
    torch.cuda.empty_cache()
    net = load()
    file = checked(out/'step72.pt')
    if sha(file.read_bytes()) != hashes['72']:
        raise ValueError('wrong weights')
    weights = torch.load(file, map_location=DEVICE, weights_only=True)
    if net.load_state_dict(weights, strict=False).unexpected_keys:
        raise ValueError('incompatible weights')
    style = bank(fast,'1.5')[torch.tensor(fixed_groups(fast,3), device=DEVICE)]
    results = []
    for r in refs:
        c = r['char']
        options = guide(net,style,batch([table[c]]*len(style)),sequence(r['points'], tolerance=.027))
        target = np.array(r['sample'], np.uint8)
        best = max(options,key=lambda ps: coverage(raster(ps),target))
        results.append(dict(char=c, source=r['source_id'], paths=[p.tolist() for p in best]))
        print(c, len(best), flush=True)
    save(out/'guided.json',dict(plan=digest(plan), origin='generated',
                                review='pending', blind=False, results=results))


if __name__ == '__main__':
    if sys.argv[2] == 'mixed':
        run(sys.argv[1], *sys.argv[3:], mixed=True)
    else:
        {'free': run, 'personal': personal}[sys.argv[2]](sys.argv[1], *sys.argv[3:])
