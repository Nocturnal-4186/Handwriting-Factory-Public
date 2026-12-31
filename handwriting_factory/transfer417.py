"""Secondary holdout experiment. SDT supplies geometry, local pen supplies width."""
from uuid import uuid4
import re
import sys

import numpy as np
import torch

from .expand417 import inventory, partition
from .factory import checked, save
from .ink415 import curves, learn, paint
from .intake414 import snapshot
from .sdt_trial import DEVICE, bank, batch, engine, fixed_groups, load, raster, sha, unpack
from .sdt_samples import coverage
from .study411 import adapt, digest, load_json
from .study45 import source


def select(c,options,ocr,pen):
    imgs = [raster(ps,2) for ps in options]
    scores = []
    for i,(ps,img) in enumerate(zip(options,imgs)):
        tokens = ocr(255-img)
        conf = float(tokens[0][1]) if len(tokens)==1 and tokens[0][0]==c else 0.
        agreement = np.mean([coverage(img,m) for m in imgs[::3]])
        scores.append((conf>.75,agreement+.33*conf-.012*len(ps),i))
    fallback = None
    for _,_,i in sorted(scores,reverse=True):
        ink = curves(options[i],pen)
        tokens = ocr(255-paint(ink))
        text = ''.join(t for t,_ in tokens)
        record = dict(ocr=text, choice=i, strokes=[s.tolist() for s in ink])
        if text==c:
            return record
        if fallback is None:
            fallback = record
    if fallback is None:
        raise ValueError('no complete output')
    return fallback


def run(writer,held):
    torch.set_num_threads(4)
    torch.manual_seed(417)
    if not re.fullmatch('[0-9a-f]{32}',held):
        raise ValueError('invalid run')
    root,_,_ = snapshot(writer)
    plan = load_json(checked(root/held),'plan.json')
    root,rows,table,prior = inventory(writer,plan['prior'],plan['excluded'])
    train,test = partition(rows,prior)
    if (plan['role']!='held-out' or plan['samples']!=digest(train)
            or plan['evaluate']!=[r['source_id'] for r in test]):
        raise ValueError('different holdout')
    out = root/uuid4().hex
    out.mkdir()
    print(out,flush=True)
    losses,hashes = adapt(out,train,table,(12,36),single_end=True,lift_weight=2.)
    torch.cuda.empty_cache()
    net = load()
    style = bank(train,'1.5')
    groups = fixed_groups(train,3)
    chars = [r['char'] for r in test]
    content = batch([table[c] for c in chars])
    options = {c:[] for c in chars}
    for step in (0,12,36):
        if step:
            path = checked(out/f'step{step}.pt')
            if sha(path.read_bytes())!=hashes[str(step)]:
                raise ValueError('changed weights')
            state = torch.load(path,map_location=DEVICE,weights_only=True)
            if net.load_state_dict(state,strict=False).unexpected_keys:
                raise ValueError('incompatible weights')
        for bias in (1.25,2.,2.6):
            net.lift_bias = bias
            for group in groups:
                styles = style[group].unsqueeze(0).expand(len(chars),-1,-1,-1,-1)
                pred = net.inference(styles,content).cpu().numpy()
                for c,seq in zip(chars,pred,strict=True):
                    ps = unpack(seq)
                    if ps and seq[:,4].any():
                        options[c].append(ps)
        print('decoded',step,flush=True)
    with source(writer)[1] as doc:
        pen = learn(doc,train)
    ocr = engine()
    results = {c:select(c,options[c],ocr,pen) for c in chars}
    save(out/'transfer.json',dict(writer=writer,held=held,plan=digest(plan),losses=losses,
        hashes=hashes,origin='generated',review='pending',results=results))
    print('OCR differences',[(c,v['ocr']) for c,v in results.items() if c!=v['ocr']])


if __name__=='__main__':
    run(*sys.argv[1:])
