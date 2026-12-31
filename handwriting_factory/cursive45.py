"""Train a cursive stroke completion model, independent of writer data."""
import hashlib
import json
import random
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import ImageFont
import torch
from torch import nn
from torch.nn import functional as F

from .ink_net import render, skeleton

BASE = Path("models/cursive45")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def block(a, b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1), nn.GroupNorm(4,b), nn.SiLU(),
                         nn.Conv2d(b,b,3,padding=1), nn.SiLU())


class Cursive(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = block(1,12)
        self.second = block(12,24)
        self.core = nn.Sequential(block(24,48), block(48,24))
        self.up = block(48,12)
        self.end = nn.Sequential(block(24,12), nn.Conv2d(12,1,1))

    def forward(self, x):
        a = self.first(x)
        b = self.second(F.avg_pool2d(a,2))
        low = self.core(F.avg_pool2d(b,2))
        mid = self.up(torch.cat([b,F.interpolate(low,scale_factor=2)],1))
        return self.end(torch.cat([a,F.interpolate(mid,scale_factor=2)],1)).sigmoid()


def tensor(a):
    return torch.as_tensor(np.array(a),device=DEVICE,dtype=torch.float32)[:,None]


def objective(pred, target, center):
    # Equal weighting per image. Extra recall on hairlines and thin connections.
    loss = 0
    for k in (1,4,8):
        p,y = (F.avg_pool2d(z,k) for z in (pred,target))
        loss += (1-(2*(p*y).sum((2,3))+1)/((p.square()+y.square()).sum((2,3))+1)).mean()
    recall = (center*(1-pred)).sum((2,3))/(center.sum((2,3))+1)
    return loss + .35*recall.mean()


def pretrain():
    torch.manual_seed(45)
    chars = [bytes([a,b]).decode("gb2312") for a in range(176,215) for b in range(161,255)]
    chars = random.Random(45).sample(chars,512)
    import os
    if not os.environ.get("HF_TRAIN_FONTS"):
        raise ValueError("Set HF_TRAIN_FONTS to legally licensed local font files separated by the OS path separator")
    fonts = [Path(s) for s in os.environ["HF_TRAIN_FONTS"].split(os.pathsep) if s]
    images = []
    centers = []
    for path in fonts:
        font = ImageFont.truetype(str(path),160)
        for c in chars:
            im = render(font,c)
            images.append(np.asarray(im)/255)
            centers.append(skeleton(im))
        print(path,flush=True)
    target,center = tensor(images),tensor(centers)
    net = Cursive().to(DEVICE, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,1200,eta_min=.0001)
    for step in range(1200):
        ids = torch.randint(len(images),(12,),device=DEVICE)
        y,z = target[ids],center[ids]
        drop = F.interpolate((torch.rand(12,1,16,16,device=DEVICE)>.12).float(),scale_factor=6)
        with torch.autocast(DEVICE,dtype=torch.bfloat16,enabled=DEVICE=="cuda"):
            pred = net(z*drop)
        loss = objective(pred.float(),y,z)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step%200==0:
            print(step,loss.item(),flush=True)
    BASE.mkdir(exist_ok=False)
    path = BASE/'base.pt'
    torch.save(net.state_dict(),path)
    (BASE/'base.json').write_text(json.dumps(dict(chars=chars,steps=1200,
        fonts={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in fonts},
        sha256=hashlib.sha256(path.read_bytes()).hexdigest())))


if __name__ == "__main__":
    pretrain()
