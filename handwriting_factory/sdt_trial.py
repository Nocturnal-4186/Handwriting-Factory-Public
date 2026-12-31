"""Personalization of the released Chinese SDT. All data stay in one writer workspace."""
from collections import defaultdict
from pathlib import Path
from uuid import uuid4
import json
import random

import cv2 as cv
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from . import sdt_network as sdt
from .factory import checked, read
from .screen45 import engine
from .sdt_samples import raster, coverage, sha
from .study45 import source

BASE = Path("models/sdt46")
DIGEST = "e23ae03af8099c9fa09bc4f1b80dad3f3457cc73e651e4f6e23ff6aa1e41aa89"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def sequence(paths, *, tolerance=.06):
    coords = []
    for path in paths:
        coords.extend([x,y,1,0,0] for x,y in path)
        coords[-1][2:] = [0,1,0]
    # normalize_xys reserves the last row for an end token.
    norm = sdt.normalize_xys(np.array(coords + [[0,0,0,0,1]]))[:-1]
    seq = []
    start = 0
    for path in paths:
        curve = norm[start:start+len(path),:2].astype("f")
        points = cv.approxPolyDP(curve,tolerance,False).reshape(-1,2)
        seq.extend([x,y,1,0,0] for x,y in points)
        seq[-1][2:] = [0,1,0]
        start += len(path)
    # The origin is implicit during decoding. Preserve a lift at the origin.
    if seq[0][3]:
        seq.insert(0, [*seq[0][:2],1,0,0])
    out = np.array(seq,dtype="f")
    out[1:,:2] = np.diff(out[:,:2],axis=0)
    out[0,:2] = 0
    return out


def unpack(pred):
    strokes,stroke = [],[[0.,0.]]
    xy = np.zeros(2)
    for row in pred:
        if row[4]:
            break
        xy += row[:2]
        stroke.append(xy.copy())
        if row[3]:
            strokes.append(np.array(stroke))
            stroke = []
    if stroke:
        strokes.append(np.array(stroke))
    return strokes


def select(rows):
    train = defaultdict(list)
    for r in rows:
        if r["role"]=="train" and r["score"]>=.90:
            train[r["char"]].append(r)
    selected = []
    for group in train.values():
        selected.extend(sorted(group,key=lambda r:-r["score"])[:4])
    return selected


def load():
    import hashlib
    with checked(BASE/"checkpoint.pth").open("rb") as stream:
        if hashlib.file_digest(stream,"sha256").hexdigest()!=DIGEST:
            raise ValueError("wrong SDT weights")
        stream.seek(0)
        weights = torch.load(stream,map_location="cpu",weights_only=True)
    net = sdt.SDTGenerator()
    net.load_state_dict(weights,strict=True)
    return net.eval().to(DEVICE)


def batch(items):
    return torch.as_tensor(np.stack(items),device=DEVICE,dtype=torch.float32)[:,None]/255


def bank(rows,mode):
    images = []
    for r in rows:
        if mode=="raw":
            images.append(np.array(r["sample"],dtype="uint8"))
        else:
            images.append(raster([np.array(p) for p in r["points"]],float(mode)))
    return batch(images)


def fixed_groups(rows,num=4):
    rng = random.Random(46)
    classes = defaultdict(list)
    for i,row in enumerate(rows):
        classes[row["char"]].append(i)
    return [[rng.choice(classes[c]) for c in rng.sample(sorted(classes),15)] for _ in range(num)]


def lift_loss(pred, target, lift_weight=3.):
    """Weight scarce pen lifts. Targets are dx, dy, down, up, end."""
    active = target[..., 4] == 0
    states = target[..., 2:5][active].argmax(-1)
    return torch.nn.functional.cross_entropy(
        pred[..., :3][active], states, weight=pred.new_tensor([1., lift_weight, 1.]))


def trajectory_loss(pred, target, lift_weight=3.):
    """One end event per trajectory. Longer batch neighbours add no supervision."""
    active = target[..., 4] == 0
    lengths = active.sum(1)
    valid = torch.arange(target.size(1), device=target.device) <= lengths[:, None]
    return (sdt.pen_loss(pred[valid], target[valid], lengths)
            + lift_loss(pred, target, lift_weight))


def train_step(net,optim,selected,style,content,rng,*,single_end=False,lift_weight=3.):
    ids = rng.sample(range(len(selected)),8)
    seqs = [sequence(selected[i]["points"]) for i in ids]
    coords = torch.zeros(len(ids),max(map(len,seqs))+1,5,device=DEVICE)
    coords[:,:,4] = 1
    for i,seq in enumerate(seqs):
        coords[i,:len(seq)] = torch.as_tensor(seq,device=DEVICE)
    lengths = torch.tensor(list(map(len,seqs)),device=DEVICE)
    refs = [rng.sample([i for i,row in enumerate(selected) if row["char"]!=selected[j]["char"]],15)
            for j in ids]
    pred = net.decode(style[torch.tensor(refs,device=DEVICE)],coords[:,1:-1],content[ids])
    if single_end:
        loss = trajectory_loss(pred, coords[:,1:], lift_weight)
    else:
        loss = sdt.pen_loss(pred,coords[:,1:],lengths) + lift_loss(pred, coords[:,1:],lift_weight)
    if not loss.isfinite():
        raise ValueError("non-finite loss")
    optim.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
    optim.step()
    return loss.item()


def connected(img):
    stats = cv.connectedComponentsWithStats((img<128).astype("uint8"))[2][1:,4]
    return float(stats.max()/stats.sum()) if len(stats) else 0.


def assess(img,samples):
    scores = []
    for s in samples:
        ref = np.array(s["sample"],dtype="uint8")
        gap = abs(connected(ref)-connected(img))
        scores.append([coverage(img,ref),gap])
    return np.mean(scores,axis=0).tolist() if scores else None


def infer(net,style,groups,content,chars,ocr):
    # Select without seeing the target writer's held-out image or pen paths.
    count = len(chars)
    choices = defaultdict(list)
    for g in groups:
        refs = style[g].unsqueeze(0).expand(count,-1,-1,-1,-1)
        output = net.inference(refs,content,max_len=110).cpu().numpy()
        for c,pred in zip(chars,output):
            paths = unpack(pred)
            img = raster(paths,2.4)
            text = ocr(255-img)
            match = len(text)==1 and text[0][0]==c
            score = float(text[0][1]) if match else 0.
            choices[c].append(dict(img=img,paths=[p.tolist() for p in paths],
                                   ocr="".join(t for t,_ in text),confidence=score))
    best = {}
    for c,items in choices.items():
        def quality(item):
            similarity = np.mean([coverage(item["img"],x["img"]) for x in items])
            return (item["confidence"]>.75,item["confidence"]*.3+similarity)
        best[c] = max(items,key=quality)
    return best


def evaluate(net,style,groups,content,chars,ocr,rows):
    best = infer(net,style,groups,content,chars,ocr)
    for c,r in best.items():
        r["metrics"] = assess(r["img"],[s for s in rows if s["char"]==c])
    return best


def summary(best):
    values = [r["metrics"] for r in best.values() if r["metrics"]]
    return dict(correct=sum(r["ocr"]==c for c,r in best.items()),count=len(best),
                mean=np.mean(values,axis=0).tolist() if values else None)


def index_data(writer, *, archive=False):
    root,doc = source(writer)
    doc.close()
    if not archive and (root.parent/'eval414').exists():
        raise ValueError('Legacy SDT samples quarantined. Use the reviewed 4.14 intake.')
    workspace = checked(root.parent/"eval46")
    bundle = json.loads(read(workspace/"samples.json",12000000))
    if bundle["writer"]!=writer or bundle["pdf"]!=checked(root/"source.sha256").read_text():
        raise ValueError("sample source mismatch")
    excluded = set(json.loads(read(root/"exclude.json",200000)))
    rows = [r for r in bundle["rows"] if r["key"] not in excluded]
    cfg = json.loads(read(workspace/"selection.json",32768))
    if any(r["role"]!=("test" if r["char"] in cfg["test"] else "dev" if r["char"] in cfg["dev"] else "train") for r in rows):
        raise ValueError("split mismatch")
    with np.load(checked(BASE/"content.npz"),allow_pickle=False) as pack:
        table = dict(zip(pack["chars"],pack["glyphs"],strict=True))
    return workspace,rows,cfg,table


def run(writer):
    torch.set_num_threads(4)
    torch.manual_seed(46)
    workspace,rows,cfg,table = index_data(writer)
    train = select(rows)
    held = set(cfg["test"]+cfg["dev"])
    if held & {r["char"] for r in train}:
        raise ValueError("overlap")
    chars = "".join(c for c in cfg["dev"] if any(r["char"]==c for r in rows))
    dest = workspace/uuid4().hex
    dest.mkdir()
    print(dest,len(train),len(set(r["char"] for r in train)),flush=True)
    ocr = engine()
    net = load()
    groups = fixed_groups(train,3)
    content = batch([table[c] for c in chars])
    train_content = batch([table[r["char"]] for r in train])
    out = []
    def trial(mode,step,bias=0.):
        net.lift_bias = bias
        best = evaluate(net,bank(train,mode),groups,content,chars,ocr,rows)
        stats = summary(best)
        print(mode,step,bias,stats,[len(r["paths"]) for r in best.values()],flush=True)
        out.append(dict(mode=mode,step=step,bias=bias,stats=stats,
                        results={c:{**r,"img":r["img"].tolist()} for c,r in best.items()}))
        (dest/"dev.json").write_text(json.dumps(out,ensure_ascii=False),encoding="utf8")
    for mode in ("raw","1.5","2.5"):
        trial(mode,0)
    def rank(row):
        hit,gap = row["stats"]["mean"]
        return row["stats"]["correct"]+.9*hit-.45*gap
    mode = max(out,key=rank)["mode"]
    style = bank(train,mode)
    net.requires_grad_(False)
    for mod in [net.gly_decoder.layers[-1],net.wri_decoder.layers[-1],net.EmbtoSeq]:
        mod.requires_grad_(True)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=4e-5)
    rng = random.Random(46)
    losses = []
    for step in range(1,37):
        losses.append(train_step(net,opt,train,style,train_content,rng))
        if step in (6,12,18,24,30,36):
            for bias in (0.,1.3,1.7,2.,2.3,2.6):
                trial(mode,step,bias)
            index_data(writer)
            torch.save({n:p.detach().cpu() for n,p in net.named_parameters() if p.requires_grad},
                       dest/f"step{step}.pt")
    (dest/"training.json").write_text(json.dumps(dict(writer=writer,base=DIGEST,groups=groups,
        lift_target="down-up-end", sequence_format=2,
        samples=[r["key"] for r in train],losses=losses),ensure_ascii=False),encoding="utf8")


if __name__=="__main__":
    import sys
    run(sys.argv[1])



