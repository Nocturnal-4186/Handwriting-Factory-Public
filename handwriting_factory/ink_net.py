"""Few-shot ink renderer. Learn local stroke appearance on generic typefaces only."""
import io
from pathlib import Path

import json
import numpy as np
from PIL import Image, ImageFont
import torch
from torch import nn
import torch.nn.functional as F

VERSION = "ink-net-v1"


def render(font, char):
    mask = font.getmask(char, mode="L")
    if not mask.getbbox() or bytes(mask) == bytes(font.getmask("\uffff", mode="L")):
        raise ValueError("unsupported character " + char)
    im = Image.frombytes("L", mask.size, bytes(mask)).point(lambda x: 255 if x >= 128 else 0)
    im = im.crop(im.getbbox())
    im.thumbnail((64, 64), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (96, 96))
    canvas.paste(im, ((96-im.width)//2, (96-im.height)//2))
    return canvas.point(lambda x: 255 if x >= 128 else 0)


def skeleton(im):
    # Zhang-Suen thinning, preserving endpoints and connectivity.
    a = np.pad((np.asarray(im) > 0).astype(np.uint8), 1)
    while True:
        count = a.sum()
        for k in (0, 2):
            ring = [a[i:i+96, j:j+96] for i,j in
                    [(0,1),(0,2),(1,2),(2,2),(2,1),(2,0),(1,0),(0,0)]]
            n = sum(ring)
            t = sum((1-x)*y for x,y in zip(ring, ring[1:]+ring[:1]))
            p,q,r,s = ring[::2]
            block = p*q*r + q*r*s if not k else p*q*s + p*r*s
            a[1:-1,1:-1][(n>=2)&(n<=6)&(t==1)&(block==0)] = 0
        if a.sum() == count:
            return a[1:-1,1:-1].copy()


class InkNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for i,o in [(1,16),(16,32),(32,48),(48,64)]:
            layers += [nn.Conv2d(i,o,3,2,1),nn.SiLU()]
        self.encoder = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                     nn.Linear(64,16),nn.Tanh())
        self.content = nn.Sequential(nn.Conv2d(1,16,5,padding=2),nn.SiLU(),
                                     nn.Conv2d(16,24,3,padding=1),nn.SiLU())
        self.paint = nn.Sequential(nn.Conv2d(40,24,3,padding=1),nn.SiLU(),
                                   nn.Conv2d(24,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,1,1))

    def forward(self, x, style):
        return self.paint(torch.cat([self.content(x),style[:,:,None,None].expand(-1,-1,*x.shape[-2:])],1))


def pretrain(fonts, dest, steps=2400):
    from .factory import save
    from .glyph_job import sha
    import random
    torch.manual_seed(43)
    chars = [bytes([a,b]).decode("gb2312") for a in range(176,215) for b in range(161,255)]
    chars = random.Random(43).sample(chars, 384)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bank = []
    for path in fonts:
        font = ImageFont.truetype(str(path),160)
        images = [render(font,c) for c in chars]
        ink = np.stack([np.asarray(im) for im in images]) / 255
        bank.append(np.stack([np.stack([skeleton(im) for im in images]),ink],1))
        print(path.name,flush=True)
    bank = torch.tensor(np.stack(bank),device=device,dtype=torch.float32)
    net = InkNet().to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0001)
    for step in range(steps):
        idx = torch.randint(len(fonts),(12,),device=device)
        col = torch.randint(len(chars),(12,),device=device)
        pair = bank[idx,col]
        ref = bank[idx,(col+1)%len(chars),1:]
        # Vary pen width jointly for reference and distinct query.
        y = torch.cat([pair[:,1:],ref],1)
        amount = torch.rand(12,1,1,1,device=device)*1.6-.8
        y = y + amount.relu()*(F.max_pool2d(y,3,1,1)-y) + (-amount).relu()*(-F.max_pool2d(-y,3,1,1)-y)
        with torch.autocast(device,dtype=torch.bfloat16,enabled=device=="cuda"):
            pred = net(pair[:,:1],net.encoder(y[:,1:]))
            loss = F.binary_cross_entropy_with_logits(pred,y[:,:1])
        opt.zero_grad()
        loss.backward()
        opt.step()
        scheduler.step()
        if step%300==0:
            print(step,loss.item(),flush=True)
    dest.mkdir(parents=True,exist_ok=False)
    with (dest/"weights.npz").open("xb") as f:
        np.savez(f,**{k:v.cpu().numpy() for k,v in net.state_dict().items()})
    save(dest/"model.json",dict(version=VERSION,seed=43,steps=steps,characters="".join(chars),
         fonts={p.name:sha(p.read_bytes()) for p in fonts},sha256=sha((dest/"weights.npz").read_bytes())))


def load_net(root):
    from .factory import checked, read
    from .glyph_job import sha
    path = checked(checked(root / "models") / VERSION)
    meta = json.loads(read(path / "model.json", 64000))
    raw = read(path / "weights.npz", 2_000_000)
    if meta["version"] != VERSION or sha(raw) != meta["sha256"]:
        raise ValueError("wrong ink model version or checksum")
    net = InkNet()
    with np.load(io.BytesIO(raw), allow_pickle=False) as weights:
        state = {k:torch.from_numpy(weights[k]) for k in net.state_dict()}
    if any(not v.isfinite().all() for v in state.values()):
        raise ValueError("invalid weights")
    net.load_state_dict(state)
    return net.eval().requires_grad_(False), meta


def adapt(net, training):
    # Give every reference character equal influence, even with many captures.
    styles, real, content, strokes = [], [], [], []
    for template, samples in training.values():
        images = torch.tensor(np.stack([np.asarray(s) for s in samples]))[:,None].float()/255
        styles.append(net.encoder(images).mean(0))
        real.append(images.mean(0))
        content.append(skeleton(template))
        strokes.append((torch.tensor(np.stack([skeleton(s) for s in samples]))[:,None].float(), images))
    style = torch.stack(styles).mean(0,keepdim=True)
    target = torch.stack(real)
    x = torch.tensor(np.stack(content))[:,None].float()
    # Self-supervision from the writer's own skeletons and original ink.
    # Only the local painter changes. No writer parameters leave this trial.
    net.paint.requires_grad_(True)
    brush = torch.optim.AdamW(net.paint.parameters(), lr=.0004)
    for i in range(36):
        batch = [(a[i % len(a)], b[i % len(b)]) for a,b in strokes]
        lines, ink = [torch.stack(t) for t in zip(*batch)]
        output = net(lines, style.expand(len(lines),-1))
        brush.zero_grad()
        F.binary_cross_entropy_with_logits(output, ink).backward()
        brush.step()
    net.requires_grad_(False)
    logits = net(x, style.expand(len(x),-1))
    # Learn one smooth displacement field across characters, never individual strokes.
    control = torch.zeros(1,2,4,4,requires_grad=True)
    bias = torch.zeros(1,requires_grad=True)
    opt = torch.optim.Adam([control,bias],lr=.18)
    for _ in range(60):
        pred = warp((logits+bias).sigmoid(),control)
        loss = (pred.mean()-target.mean()).abs()*2 + .0004*control.square().mean()
        for n in (4,12):
            u,v = [F.avg_pool2d(z,n,n) for z in (pred,target)]
            loss = loss + 1 - 2*(u*v).sum()/(u.square().sum()+v.square().sum()+1e-6)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return style, control.detach(), bias.detach()


def warp(image, control):
    axis = torch.linspace(-1,1,96)
    y,x = torch.meshgrid(axis,axis,indexing="ij")
    d = F.interpolate(control,size=96,mode="bicubic",align_corners=True).permute(0,2,3,1)
    grid = torch.stack([x,y],-1) + d/47.5
    return F.grid_sample(image,grid.expand(len(image),-1,-1,-1),align_corners=True)


def generate(root, training, queries):
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(min(4,threads))
        net, meta = load_net(root)
        style,control,bias = adapt(net,training)
        out = {}
        for c,template in queries.items():
            x = torch.from_numpy(skeleton(template))[None,None].float()
            # Retain short dots and isolated strokes even when the painter is uncertain.
            painted = (net(x,style)+bias.clamp(-.65,.65)).sigmoid()
            core = F.max_pool2d(x,3,1,1)*.57
            p = warp(torch.maximum(painted,core),control)
            out[c] = Image.fromarray((p[0,0].numpy() >= .5).astype(np.uint8)*255)
        return out, dict(weights_sha256=meta["sha256"],pretrain_steps=meta["steps"],
                         pretrain_overlap=sorted(set(queries)&set(meta["characters"])),
                         style=style.tolist(),control=control.tolist(),bias=bias.item())
    finally:
        torch.set_num_threads(threads)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("dest",type=Path)
    parser.add_argument("fonts",type=Path,nargs="+")
    args = parser.parse_args()
    pretrain(args.fonts,args.dest)
