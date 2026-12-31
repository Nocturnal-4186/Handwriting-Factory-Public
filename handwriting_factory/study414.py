"""Refit from released SDT weights. Never load a previous personal checkpoint."""
from uuid import uuid4
import sys

import numpy as np
import torch

from .factory import checked, save
from .intake414 import snapshot, split
from .sdt_samples import sha
from .sdt_trial import BASE, DIGEST, DEVICE, bank, batch, fixed_groups, infer, load
from .study411 import adapt, digest, load_json
from .screen45 import engine
from .motion412 import measured
from .brush413 import evaluate
from .pen411 import average, packed


def dataset(writer):
    path, records, rows = snapshot(writer)
    train, refs = split(records,rows)
    with np.load(checked(BASE/'content.npz'),allow_pickle=False) as data:
        table = dict(zip(data['chars'],data['glyphs'],strict=True))
    chars = ''.join(dict.fromkeys(r['char'] for r in refs))
    if set(chars) & {r['char'] for r in train} or any(r['char'] not in table for r in refs+train):
        raise ValueError('overlap or unknown character')
    return path,train,refs,chars,table


def run(writer):
    torch.set_num_threads(4)
    torch.manual_seed(414)
    root, train, refs, chars, table = dataset(writer)
    dest = root/uuid4().hex
    dest.mkdir()
    print(dest,len(train),len(set(r['char'] for r in train)),chars,flush=True)
    steps = (12,24)
    plan = dict(writer=writer, snapshot=root.name, base=DIGEST, steps=steps, bias=1.7,
                train=[r['source_id'] for r in train], training=digest(train),
                recheck=[r['source_id'] for r in refs], sources=digest(refs),
                chars=chars, role='correction-recheck', blind=False)
    save(dest/'plan.json',plan)
    losses, hashes = adapt(dest,train,table,steps,single_end=True)
    save(dest/'training.json',dict(plan=digest(plan),losses=losses,hashes=hashes))
    torch.cuda.empty_cache()
    net,ocr = load(),engine()
    style = bank(train,'1.5')
    groups = fixed_groups(train,3)
    content = batch([table[c] for c in chars])
    versions = {}
    for step in (0,*steps):
        if step:
            file = checked(dest/f'step{step}.pt')
            if sha(file.read_bytes())!=hashes[str(step)]:
                raise ValueError('changed weights')
            weights = torch.load(file,map_location=DEVICE,weights_only=True)
            if net.load_state_dict(weights,strict=False).unexpected_keys:
                raise ValueError('wrong weights')
        net.lift_bias = plan['bias']
        items = infer(net,style,groups,content,chars,ocr)
        versions[str(step)] = packed({c:dict(v,step=step,family='SDT',bias=plan['bias'])
                                      for c,v in items.items()})
    pred = dict(writer=writer,origin='generated',review='pending',plan=digest(plan),versions=versions)
    save(dest/'predictions.json',pred)
    score(dest,refs)


def score(dest, refs):
    plan = load_json(dest,'plan.json')
    pred = load_json(dest,'predictions.json')
    if (digest(plan)!=pred['plan'] or digest(refs)!=plan['sources']
            or pred['writer']!=plan['writer'] or pred['origin']!='generated'):
        raise ValueError('mismatched recheck')
    scores = {}
    for step,items in pred['versions'].items():
        scores[step] = evaluate({c:measured(v) for c,v in items.items()},refs)
        print(step,np.round(average(scores[step])[:6],4),
              'OCR mismatches',[(c,v['ocr']) for c,v in items.items() if c!=v['ocr']],flush=True)
    save(dest/'results.json',dict(writer=plan['writer'], predictions=digest(pred),
         status='correction-recheck', blind=False, scores=scores, refs=refs))


if __name__=='__main__':
    run(sys.argv[1])
