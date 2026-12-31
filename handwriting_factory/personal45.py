"""Local cursive adaptation and character-disjoint evaluation."""
import hashlib
import json
import re
from html import escape
from pathlib import Path
from uuid import uuid4

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import torch
from torch.nn import functional as F

from .cursive45 import BASE, DEVICE, Cursive, objective, tensor
from .factory import checked, read
from .ink_net import render, skeleton
from .screen45 import engine
from .study45 import source


def digest(data):
    return hashlib.sha256(data).hexdigest()


def samples(root):
    red = checked(root / "red")
    counts = json.loads(read(root / "counts.json", 65536))
    seen = set()
    for page,count in enumerate(counts,1):
        if count < 3:
            continue
        for r in json.loads(read(red / f"{page}.json", 1000000)):
            if (r["page"] != page or not re.fullmatch(f"{page}-[0-9]+", r["line"])
                    or not re.fullmatch("[一-鿿]", r["char"])):
                raise ValueError("invalid provenance")
            path = red / (r["line"] + ".png")
            raw = read(path, 1000000)
            im = 255-cv.imdecode(np.frombuffer(raw,np.uint8),0)
            x,y = r["offset"]
            w,h = r["box"][2:]
            patch = im[y:y+h,x:x+w]
            key = digest(patch.tobytes())
            if key in seen or patch.shape != (h,w):
                continue
            seen.add(key)
            stats = cv.connectedComponentsWithStats(patch)[2][1:,4]
            if stats.min() < 5 or min(r["confidence"]) < .90 or min(w,h)<28:
                continue
            out = Image.new("L",(96,96))
            size = tuple(round(64*v/max(w,h)) for v in (w,h))
            out.paste(Image.fromarray(patch).resize(size),tuple((96-v)//2 for v in size))
            yield dict(r,line_sha256=digest(raw),crop_sha256=key,review="pending",
                       largest=float(stats.max()/stats.sum())),out.point(lambda p:255 if p>=128 else 0)


def split(rows,previous):
    pool = sorted({r["char"] for r,_ in rows}-set(previous), key=lambda c:digest(c.encode()))
    if len(pool)<12:
        raise ValueError("too few independent characters")
    hold = pool[:8]
    training = []
    for r,im in sorted(rows,key=lambda row:-min(row[0]["confidence"])):
        c = r["char"]
        if c not in hold and c not in previous and sum(a["char"]==c for a,_ in training)<4:
            training.append((r,im))
    return training,hold


def adapt(training,queries,export=None):
    torch.manual_seed(45)
    font = ImageFont.truetype("STXINGKA.TTF",160)
    inputs = [skeleton(render(font,r["char"])) for r,_ in training]
    x = tensor(inputs)
    y = tensor([np.asarray(im)/255 for _,im in training])
    center = tensor([skeleton(im) for _,im in training])
    query = tensor([skeleton(render(font,c)) for c in queries])
    net = Cursive().to(DEVICE)
    path = BASE/"base.pt"
    meta = json.loads((BASE/"base.json").read_bytes())
    if digest(path.read_bytes())!=meta["sha256"]:
        raise ValueError("wrong base")
    net.load_state_dict(torch.load(path,map_location=DEVICE,weights_only=True))
    # A smooth shared warp limits memorization of individual characters.
    offsets = torch.zeros(1,2,5,5,device=DEVICE,requires_grad=True)
    axis = torch.linspace(-1,1,96,device=DEVICE)
    grid = torch.stack(torch.meshgrid(axis,axis,indexing="xy"),-1)[None]
    def predict(z):
        return warp(net(z))
    def warp(pixels):
        z = pixels
        shift = F.interpolate(offsets.tanh(),size=(96,96),mode="bicubic",align_corners=True)
        return F.grid_sample(pixels,(grid+.14*shift.permute(0,2,3,1)).expand(len(z),-1,-1,-1),
                             align_corners=True)
    with torch.no_grad():
        plain = predict(query)
    opt = torch.optim.AdamW([dict(params=[offsets],lr=.035),
                             dict(params=net.parameters(),lr=.00008)])
    losses = []
    with torch.no_grad():
        original = net(x)
    for step in range(100):
        idx = torch.randint(len(x),(12,),device=DEVICE)
        # Reconstruct real handwriting from its own damaged skeleton.
        mask = F.interpolate((torch.rand(12,1,24,24,device=DEVICE)>.08).float(),scale_factor=4)
        pred = net(center[idx]*mask)
        aligned = warp(original[idx])
        loss = (objective(pred,y[idx],center[idx]) + objective(aligned,y[idx],center[idx])
                + .3*offsets.square().mean() + .15*(pred*(1-pred)).mean())
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    with torch.no_grad():
        personal = ((predict(query)-.34)*2.5).clamp(0,1)
    if export is not None:
        export.update(net=net.state_dict(), offsets=offsets.detach().cpu())
    def convert(batch):
        return [Image.fromarray(np.uint8(a*255)) for a in batch[:,0].cpu().numpy()]
    return convert(plain),convert(personal),losses,meta


def metrics(im,ref):
    a,b = np.asarray(im)>=128,np.asarray(ref)>=128
    def cover(src,dst):
        thin = skeleton(Image.fromarray(src.astype('uint8')))
        return float((thin*cv.dilate(dst.astype('uint8'),np.ones((5,5),np.uint8))).sum()/max(1,thin.sum()))
    def share(mask):
        areas = cv.connectedComponentsWithStats(mask.astype('uint8'))[2][1:,4]
        return float(areas.max()/areas.sum()) if areas.size else 0.
    p,q = cover(a,b),cover(b,a)
    return dict(dice=float(2*(a&b).sum()/(a.sum()+b.sum())),center=2*p*q/max(1e-6,p+q),
                connection_gap=abs(share(a)-share(b)))


def run(writer, previous_id):
    root,doc = source(writer)
    if not re.fullmatch("[0-9a-f]{32}",previous_id):
        raise ValueError("invalid trial")
    old = checked(checked(root.parent/"style-trials")/previous_id)
    previous = json.loads(read(old/"manifest.json",10000000))
    if previous["writer_id"]!=writer:
        raise ValueError("writer mismatch")
    exclude = set(json.loads(read(root/"exclude.json",100000))) if (root/"exclude.json").exists() else set()
    rows = [(r,im) for r,im in samples(root) if r["crop_sha256"] not in exclude]
    training,hold = split(rows,list(previous["reference_ids"])+[r["character"] for r in previous["records"]])
    used = {r["crop_sha256"] for r,_ in training}
    dev_chars = sorted({r["character"] for r in previous["records"] if (old/f"{ord(r['character']):04X}-real.png").is_file()} - set(hold))[:3]
    extra = [c for c in "山川日月水木" if c not in {r["char"] for r,_ in rows} and c not in dev_chars][:4]
    queries = hold + dev_chars + extra
    plain,personal,losses,meta = adapt(training,queries)
    source(writer)[1].close()
    dest = root/uuid4().hex
    dest.mkdir()
    ocr = engine()
    records = []
    sheet = Image.new("L",(640,66+96*len(queries)),255)
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("simhei.ttf",19)
    for j,title in enumerate(["目标","预训练","个人微调","本人实采","识别结果"]):
        draw.text((22+120*j,18),title,font=font,fill=0)
    for i,(c,a,b) in enumerate(zip(queries,plain,personal)):
        refs = [im for r,im in rows if r["char"]==c] if c in hold else []
        if c in dev_chars:
            refs = [ImageOps.invert(Image.open(checked(old/f"{ord(c):04X}-real.png")).convert("L"))]
        y = 58+i*96
        draw.text((29,y+32),c,font=font,fill=0)
        record = dict(char=c,origin="generated",review="pending",group="holdout" if c in hold else
                      "development" if refs else "new",reference_count=len(refs))
        labels = []
        for j,(name,pic) in enumerate([("base",a),("personal",b)]):
            pred = ''.join(k for k,_ in ocr(np.asarray(pic)))
            labels.append(pred or "？")
            sheet.paste(ImageOps.invert(pic),(112+120*j,y))
            filename = f"{ord(c):04X}-{name}.png"
            ImageOps.invert(pic).save(dest/filename)
            record[name] = dict(ocr=pred,metrics=[metrics(pic,ref) for ref in refs],file=filename,
                                sha256=digest((dest/filename).read_bytes()))
        if refs:
            sheet.paste(ImageOps.invert(refs[0]),(352,y))
        draw.text((500,y+32)," → ".join(labels),font=font,fill=0)
        records.append(record)
    sheet.save(dest/"compare.png")
    summary = {}
    for group in ("holdout","development","new"):
        subset = [r for r in records if r["group"]==group]
        summary[group] = {}
        for name in ("base","personal"):
            entry = dict(correct=sum(r[name]["ocr"]==r["char"] for r in subset),count=len(subset))
            if subset and group!="new":
                for metric in ("dice","center","connection_gap"):
                    entry[metric] = float(np.mean([np.mean([m[metric] for m in r[name]["metrics"]]) for r in subset]))
            summary[group][name] = entry
    cards = []
    for i,(r,pic) in enumerate(rows):
        r["role"] = ("训练" if r["crop_sha256"] in used else "留出" if r["char"] in hold
                     else "开发对照" if r["char"] in dev_chars else "备用")
        ImageOps.invert(pic).save(dest/f"s{i}.png")
        cards.append(f'<a href="../red/{r["line"]}.png"><img src="s{i}.png"><br>{r["char"]} · 第 {r["page"]} 页<br>{r["role"]}</a>')
    info = dict(writer_id=writer,pdf_sha256=(root/"source.sha256").read_text(),model="cursive45",
                base_sha256=meta["sha256"],reference_trial=previous_id,losses=losses,
                holdout=hold,summary=summary,records=records,samples=[r for r,_ in rows])
    (dest/"manifest.json").write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf8")
    (dest/"index.html").write_text(f"""<!doctype html><meta charset=utf-8><title>个人字形实验 4.5</title>
    <style>body{{font:16px/1.7 Microsoft YaHei;max-width:1050px;margin:auto;padding:28px;background:#f3f5f3;color:#123732}}
    section{{display:flex;flex-wrap:wrap;gap:10px}}a{{background:white;padding:12px;text-align:center;color:#18584a;text-decoration:none}}
    a:hover{{outline:2px solid teal}}img{{max-width:100%}}</style>
    <h1>{escape(writer)} · 个人字形实验 4.5</h1>分别展示按字留出、开发对照、无实采对照的试写。
    识别结果按预训练 → 微调排列。实采栏展示首例，统计覆盖所有同字留出样本。<br>
    <img src="compare.png"><h2>实采候选 · {len(rows)} 张，{len(set(r["char"] for r,_ in rows))} 字</h2>
    <p>点击查看原笔迹片段。全部待复核。训练选用 {len(training)} 张，其余均未参与个人微调。</p>
    <section>{''.join(cards)}</section>""",encoding="utf8")
    print(dest,len(rows),len(training),summary)


if __name__=="__main__":
    import sys
    run(*sys.argv[1:])


