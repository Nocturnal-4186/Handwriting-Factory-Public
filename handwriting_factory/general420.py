"""Development-selected SDT transfer. Test targets are opened for scoring last."""
import random
import re
import sys
from uuid import uuid4

import numpy as np
import torch

from .factory import checked, save
from .ink415 import curves, learn
from .ink48 import paint
from .sdt_trial import DIGEST, DEVICE, bank, batch, fixed_groups, load, raster, sha, unpack
from .sdt_samples import coverage
from .smooth418 import inputs418, smooth
from .study411 import adapt, digest, load_json
from .study412 import verify_crops
from .study45 import source


def split(rows,previous,n_dev=16,n_test=32):
    pool = [r for r in rows if r['decision']=='user']
    random.Random(420).shuffle(pool)
    pages,chars = set(),set()
    def pick(count,old):
        result = []
        for r in pool:
            c,p = r['char'],r['page']
            if (c in previous)!=old or c in chars or p in pages:
                continue
            result.append(r)
            chars.add(c)
            pages.add(p)
            if len(result)==count:
                return result
        raise ValueError('insufficient independent examples')
    dev = pick(n_dev,True)
    test = pick(n_test,False)
    train = [r for r in rows if r['char'] not in chars and r['page'] not in pages]
    verify_crops(train,dev,test)
    return train,dev,test


def predict(net,style,groups,table,chars,pen,bias):
    net.lift_bias = bias
    content = batch([table[c] for c in chars])
    options = {c:[] for c in chars}
    for group in groups:
        refs = style[group].unsqueeze(0).expand(len(chars),-1,-1,-1,-1)
        outputs = net.inference(refs,content,max_len=140).cpu().numpy()
        for c,seq in zip(chars,outputs,strict=True):
            ps = unpack(seq)
            if ps and seq[:,4].any():
                options[c].append((ps,raster(ps,2)))
    result = {}
    for c,items in options.items():
        if not items:
            raise ValueError('no complete prediction')
        # Select the most consistent trajectory across reference sets.
        ps,_ = max(items,key=lambda item:sum(coverage(item[1],v[1]) for v in items))
        result[c] = [smooth(s).tolist() for s in curves(ps,pen)]
    return result


def metrics(pred,refs):
    result = {}
    for r in refs:
        strokes = pred[r['char']]
        gen = paint([np.array(s) for s in strokes])
        ref = np.array(r['sample'],np.uint8)
        a,b = gen<160,ref<160
        iou = (a&b).sum()/max(1,(a|b).sum())
        result[r['char']] = [coverage(gen,ref),float(iou),abs(len(strokes)-len(r['points']))]
    return result


def mean(scores):
    return np.mean(list(scores.values()),axis=0)


def utility(scores):
    overlap,iou,gap = mean(scores)
    return overlap+.75*iou-.025*gap


def run(writer,held):
    if not re.fullmatch('[a-f0-9]{32}',held):
        raise ValueError('invalid holdout')
    torch.set_num_threads(4)
    torch.manual_seed(420)
    root,cfg,old,rows,table = inputs418(writer)
    history = load_json(checked(root/held),'plan.json')
    if history['role']!='held-out' or history['writer']!=writer or history['snapshot']!=root.name:
        raise ValueError('wrong history')
    ids = {r['source_id']:r['char'] for r in old}
    previous = {ids[k] for k in history['evaluate']}
    train,dev,test = split(rows,previous)
    out = root/uuid4().hex
    out.mkdir()
    print(out,len(train),len({r['char'] for r in train}),len(dev),len(test),flush=True)
    steps = (12,36,60)
    biases = (1.1,1.8,2.5)
    plan = dict(writer=writer,base=DIGEST,snapshot=root.name,corrections=cfg,held=held,
                steps=steps,biases=biases,train=digest(train),dev=digest(dev),test=digest(test),
                ids=[[r['source_id'] for r in group] for group in (train,dev,test)])
    save(out/'plan.json',plan)
    losses,hashes = adapt(out,train,table,steps,single_end=True,lift_weight=2.)
    save(out/'training.json',dict(plan=digest(plan),losses=losses,hashes=hashes))
    torch.cuda.empty_cache()
    with source(writer)[1] as doc:
        pen = learn(doc,train)
    style,groups = bank(train,'1.5'),fixed_groups(train,3)
    def model(step):
        net = load()
        if step:
            path = checked(out/f'step{step}.pt')
            if sha(path.read_bytes())!=hashes[str(step)]:
                raise ValueError('weight mismatch')
            weights = torch.load(path,map_location=DEVICE,weights_only=True)
            if net.load_state_dict(weights,strict=False).unexpected_keys:
                raise ValueError('incompatible weights')
        return net
    def infer(net,group,bias):
        return predict(net,style,groups,table,[r['char'] for r in group],pen,bias)
    candidates = []
    for step in (0,*steps):
        net = model(step)
        for bias in biases:
            scores = metrics(infer(net,dev,bias),dev)
            candidates.append(dict(step=step,bias=bias,scores=scores,utility=utility(scores)))
            print(step,bias,mean(scores).round(4),flush=True)
        del net
    # Choose both configurations before generating a single test trajectory.
    choices = {name:max((v for v in candidates if bool(v['step'])==tuned),
                        key=lambda v:v['utility']) for name,tuned in [('baseline',False),('adapted',True)]}
    lock = dict(plan=digest(plan),candidates=candidates,choices=choices)
    save(out/'selection.json',lock)
    predictions = {k:infer(model(v['step']),test,v['bias']) for k,v in choices.items()}
    packet = dict(origin='generated',review='pending',selection=digest(lock),predictions=predictions)
    save(out/'predictions.json',packet)
    scores = {k:metrics(v,test) for k,v in predictions.items()}
    save(out/'scores.json',dict(predictions=digest(packet),scores=scores))
    for k,v in scores.items():
        print(k,choices[k]['step'],choices[k]['bias'],mean(v),flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
