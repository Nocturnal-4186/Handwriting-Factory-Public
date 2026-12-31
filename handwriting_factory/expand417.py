"""Expand the reviewed inventory. Keep the page-disjoint experiment separate."""
from collections import defaultdict
import random
import re
import sys
from uuid import uuid4

import numpy as np
import torch

from .factory import checked, save
from .intake414 import snapshot
from .sdt_trial import BASE, DEVICE, DIGEST, bank, batch, fixed_groups, load, sha, unpack
from .structure416 import SIZE, decoder, features, glyph, loss_fn, split_ink
from .study411 import adapt, digest, load_json
from .study412 import verify_crops
from .study45 import source


def inventory(writer, prior, excluded):
    if not re.fullmatch('[a-f0-9]{32}',prior):
        raise ValueError('invalid prior')
    root, records, raw = snapshot(writer)
    plan = load_json(checked(root/prior),'plan.json')
    if plan['writer']!=writer or plan['snapshot']!=root.name or plan['base']!=DIGEST:
        raise ValueError('changed inventory')
    groups = defaultdict(list)
    for r in records:
        if r['status'] not in ('user','screened') or r['id']==excluded:
            continue
        groups[r['char']].append(dict(raw[r['id']][1],char=r['char'],source_id=r['id'],
                                     decision=r['status'],number=r['number'],role=r['role']))
    if excluded not in raw:
        raise ValueError('unknown exclusion')
    for values in groups.values():
        values.sort(key=lambda r:(r['decision']!='user',r['source_id'] not in plan['ids'],
                                  -r['score'],r['number']))
        for i,row in enumerate(values):
            row['variant'] = i
    rows = [r for c in sorted(groups) for r in groups[c]]
    verify_crops(rows)
    with np.load(checked(BASE/'content.npz'),allow_pickle=False) as data:
        table = dict(zip(data['chars'],data['glyphs'],strict=True))
    if set(groups)-table.keys():
        raise ValueError('missing standard glyphs')
    return root,rows,table,plan['train']


def partition(rows, prior, count=30):
    candidates = [r for r in rows if r['variant']==0 and r['decision']=='user'
                  and r['char'] not in prior and r['role']!='train']
    random.Random(417).shuffle(candidates)
    test = list({r['page']:r for r in candidates}.values())[:count]
    if len(test)!=count:
        raise ValueError('insufficient independent pages')
    pages = {r['page'] for r in test}
    chars = {r['char'] for r in test}
    train = [r for r in rows if r['char'] not in chars and r['page'] not in pages]
    verify_crops(train,test)
    return train,test


def inputs(net,table,rows,center=None,scale=None):
    chunks = [features(net,table,[r['char'] for r in rows[i:i+32]]) for i in range(0,len(rows),32)]
    z = torch.cat(chunks)
    if center is None:
        center,scale = z.mean(0),z.std(0).clamp_min(.1)
    # Shared variant indicators distinguish repeated forms without per-sample IDs.
    ids = torch.tensor([r['variant'] for r in rows], device=DEVICE)
    v = torch.nn.functional.one_hot(ids,32).float().repeat(1,8)*8
    return torch.cat([(z-center)/scale,v],1),center,scale


def fit(out,net,table,rows,steps,*,objective=loss_fn):
    with source(writer=load_json(out,'plan.json')['writer'])[1] as doc:
        targets = np.stack([glyph(doc,r) for r in rows])
    target = torch.tensor(targets,device=DEVICE)
    x,center,scale = inputs(net,table,rows)
    model = decoder(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(),lr=.0013)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.000025)
    for i in range(1,steps+1):
        pred = model(x).view(-1,SIZE,4)
        loss = objective(pred,target)
        if not torch.isfinite(loss):
            raise ValueError('invalid loss')
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
        if i in (300,600,steps):
            wrong = ((pred[:,:,3]>0)!=(target[:,:,3]>0)).any(1).sum().item()
            print(i,loss.item(),'different lifts',wrong,flush=True)
    path = out/'structure.pt'
    with path.open('xb') as f:
        torch.save(dict(state=model.state_dict(),center=center,scale=scale),f)
    return sha(path.read_bytes())


@torch.no_grad()
def generate(out,net,table,rows,key):
    path = checked(out/'structure.pt')
    if sha(path.read_bytes())!=key:
        raise ValueError('wrong checkpoint')
    checkpoint = torch.load(path,map_location=DEVICE,weights_only=True)
    x,_,_ = inputs(net,table,rows,checkpoint['center'],checkpoint['scale'])
    model = decoder(x.shape[1])
    model.load_state_dict(checkpoint['state'])
    pred = model(x).view(-1,SIZE,4).cpu().numpy()
    return [[s.tolist() for s in split_ink(p)] for p in pred]


def run(writer,prior,excluded):
    torch.set_num_threads(4)
    root,rows,table,previous = inventory(writer,prior,excluded)
    train,test = partition(rows,previous)
    for role,training,evaluation,steps in [('held-out',train,test,900),('known',rows,rows,1500)]:
        torch.manual_seed(417)
        out = root/uuid4().hex
        out.mkdir()
        print(role,out,len(training),len(evaluation),flush=True)
        plan = dict(writer=writer,snapshot=root.name,prior=prior,excluded=excluded,
                    role=role,base=DIGEST,steps=steps,train=[r['source_id'] for r in training],
                    evaluate=[r['source_id'] for r in evaluation],samples=digest(training))
        save(out/'plan.json',plan)
        net = load().requires_grad_(False)
        key = fit(out,net,table,training,steps)
        predictions = generate(out,net,table,evaluation,key)
        result = dict(plan=digest(plan),origin='generated',review='pending',weights=key,
                      strokes=predictions)
        del net
        torch.cuda.empty_cache()
        if role=='held-out':
            # A separate autoregressive SDT provides a control for unknown glyphs.
            losses,hashes = adapt(out,training,table,(24,),single_end=True,lift_weight=2.)
            net = load()
            weights = checked(out/'step24.pt')
            if sha(weights.read_bytes())!=hashes['24']:
                raise ValueError('wrong SDT')
            state = torch.load(weights,map_location=DEVICE,weights_only=True)
            if net.load_state_dict(state,strict=False).unexpected_keys:
                raise ValueError('incompatible weights')
            net.lift_bias = 1.7
            style = bank(training,'1.5')[fixed_groups(training,1)[0]]
            content = batch([table[r['char']] for r in evaluation])
            output = net.inference(style.unsqueeze(0).expand(len(test),-1,-1,-1,-1),content)
            result.update(control=[[p.tolist() for p in unpack(s)] for s in output.cpu().numpy()],
                          hashes=hashes,losses=losses)
            del net,state
            torch.cuda.empty_cache()
        save(out/'results.json',result)


if __name__=='__main__':
    run(*sys.argv[1:])
