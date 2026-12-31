"""Measure short-gap reconstruction on other instances of familiar characters."""
from collections import defaultdict
from uuid import uuid4
import json
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import torch

from .cursive45 import BASE, DEVICE, Cursive, tensor, objective
from .ink_net import skeleton
from .personal45 import adapt, digest, samples, source
from .factory import checked, read


def partition(rows, held):
    groups = defaultdict(list)
    for r,im in rows:
        if r["char"] not in held:
            groups[r["char"]].append((r,im))
    train, test = [], []
    for c,group in sorted(groups.items()):
        group.sort(key=lambda x:x[0]["largest"],reverse=True)
        if len(group)>1:
            test.append(group.pop(len(group)//2))
        train.extend(group[:4])
    return train,test


def damage(im):
    z = skeleton(im)
    y,x = np.where(z)
    k = ((y-48)**2+(x-48)**2).argmin()
    mask = np.zeros_like(z)
    mask[y[k]-3:y[k]+4,x[k]-3:x[k]+4] = 1
    return z*(1-mask),mask


def run(writer,trial):
    import re
    root,doc = source(writer)
    if not re.fullmatch("[0-9a-f]{32}",trial):
        raise ValueError("invalid study")
    info = json.loads(read(checked(root/trial)/"manifest.json",2000000))
    if info["writer_id"] != writer or info["pdf_sha256"] != (root/"source.sha256").read_text():
        raise ValueError("wrong source")
    allowed = {r["crop_sha256"] for r in info["samples"]}
    rows = [(r,im) for r,im in samples(root) if r["crop_sha256"] in allowed]
    train,test = partition(rows,info["holdout"])
    weights = {}
    adapt(train,["春"],weights)
    net = Cursive().to(DEVICE).eval()
    net.load_state_dict(torch.load(BASE/"base.pt",weights_only=True,map_location=DEVICE))
    damaged,masks = zip(*(damage(im) for _,im in test))
    # Match the size of missing segments and sample their locations on real ink.
    tuned = Cursive().to(DEVICE)
    tuned.load_state_dict(weights["net"])
    center = tensor([skeleton(im) for _,im in train])
    target = tensor([np.asarray(im)/255 for _,im in train])
    opt = torch.optim.AdamW(tuned.parameters(),lr=.00006)
    for _ in range(130):
        ids = torch.randint(len(train),(12,),device=DEVICE)
        z = center[ids]
        points = torch.multinomial(z.flatten(1),5)
        holes = torch.zeros_like(z).flatten(1).scatter_(1,points,1).view_as(z)
        holes = torch.nn.functional.max_pool2d(holes,7,1,3)
        pred = tuned(z*(1-holes))
        loss = objective(pred,target[ids],z) + 2*objective(pred*holes,target[ids]*holes,z*holes)
        opt.zero_grad()
        loss.backward()
        opt.step()
    weights["net"] = tuned.state_dict()
    with torch.no_grad():
        before = net(tensor(damaged))[:,0].cpu().numpy()
        net.load_state_dict(weights["net"])
        after = net(tensor(damaged))[:,0].cpu().numpy()
    source(writer)[1].close()
    dest = root/uuid4().hex
    dest.mkdir()
    torch.save(weights,dest/"personal.pt")
    sheet = Image.new("L",(600,62+len(test)*90),255)
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("simhei.ttf",18)
    for j,title in enumerate(["目标","缺损骨架","预训练","个人补线","实采原字"]):
        draw.text((16+j*119,16),title,fill=0,font=font)
    scores = []
    for i,(r,im) in enumerate(test):
        y = 55+i*90
        draw.text((24,y+30),r["char"],font=font,fill=0)
        score = dict(char=r["char"],id=r["crop_sha256"])
        for j,p in enumerate([damaged[i],before[i],after[i],np.asarray(im)/255]):
            pic = ImageOps.invert(Image.fromarray(np.uint8(p*255))).crop((7,7,89,89))
            sheet.paste(pic,(130+119*j,y))
            if j in (1,2):
                a,b = (p>=.5)&(masks[i]>0),(np.asarray(im)>0)&(masks[i]>0)
                score["base" if j==1 else "personal"] = float(2*(a&b).sum()/max(1,a.sum()+b.sum()))
        scores.append(score)
    sheet.save(dest/"repair.png")
    data = dict(writer_id=writer,parent=trial,sha256=digest((dest/"personal.pt").read_bytes()),
                train=[r["crop_sha256"] for r,_ in train],test=scores,
                mean={k:float(np.mean([r[k] for r in scores])) for k in ("base","personal")})
    (dest/"repair.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf8")
    print(dest,len(train),len(test),data["mean"])


if __name__=="__main__":
    run(*sys.argv[1:])

