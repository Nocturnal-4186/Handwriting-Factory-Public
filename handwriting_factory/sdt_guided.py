"""Reference-guided SDT decoding for known characters only. Never use on tests."""
from collections import Counter
import json
import re
import cv2 as cv
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .factory import checked, read
from .sdt_trial import (DEVICE, bank, batch, engine, index_data, load, raster, select,
                        sequence, unpack, sha, assess)
from .sdt_report import tile
from .sdt_network import mixture_coef


def resample(path,count):
    dist = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
    return np.stack([np.interp(np.linspace(0,dist[-1],count),dist,col) for col in path.T],axis=1)


def prototype(examples):
    count = Counter(len(r["points"]) for r in examples).most_common(1)[0][0]
    group = [r for r in examples if len(r["points"])==count]
    paths = []
    for r in group:
        seq = sequence(r["points"])
        xy = np.cumsum(seq[:,:2],axis=0)
        span = max(np.ptp(xy,axis=0))
        xy = (xy-(xy.min(0)+xy.max(0))/2)/span
        paths.append(np.split(xy,np.where(seq[:,3])[0][:-1]+1))
    avg = []
    for parts in zip(*paths):
        n = max(2,round(np.median(list(map(len,parts)))))
        avg.append(np.mean([resample(p,n) for p in parts],axis=0))
    return sequence(avg),[r["key"] for r in group]


@torch.inference_mode()
def guide(net,styles,content,target):
    # The prototype supplies only the pen schedule and a soft spatial target.
    # Adjust the selected mean within its predicted uncertainty.
    n = len(styles)
    guide_xy = torch.as_tensor(target[:,:2].cumsum(0),device=DEVICE)
    pos = torch.zeros(n,2,device=DEVICE)
    output = torch.empty(n,0,5,device=DEVICE)
    for i in range(1,len(target)):
        pred = net.decode(styles,output,content)[:,-1]
        pi,dx,dy,sx,sy,*_ = mixture_coef(pred)
        means = torch.stack([dx,dy],dim=-1)
        error = (means+pos[:,None]-guide_xy[i]).square().sum(2)
        cost = error - .025*torch.log(pi.clamp_min(1e-8))
        delta = means[torch.arange(n,device=DEVICE),cost.argmin(1)]
        std = torch.stack([sx,sy],dim=-1)[torch.arange(n,device=DEVICE),cost.argmin(1)]
        residual = guide_xy[i]-pos-delta
        delta += (residual*.65).clamp(-std*1.25,std*1.25)
        pos += delta
        state = torch.as_tensor(target[i,2:],device=DEVICE).expand(n,-1)
        output = torch.cat((output,torch.cat((delta,state),1)[:,None]),1)
    return [unpack(seq) for seq in output.cpu().numpy()]


def run(writer,trial):
    if not re.fullmatch("[0-9a-f]{32}",trial):
        raise ValueError("trial")
    torch.set_num_threads(4)
    root,rows,cfg,table = index_data(writer)
    dest = checked(root/trial)
    report = json.loads(read(dest/"results.json",10000000))
    parent = report["source_trial"]
    if not re.fullmatch("[0-9a-f]{32}",parent) or report["writer"]!=writer:
        raise ValueError("wrong trial")
    src = checked(root/parent)
    meta = json.loads(read(src/"training.json",1000000))
    train = select(rows)
    if meta["samples"]!=[r["key"] for r in train]:
        raise ValueError("changed samples")
    ocr = engine()
    net = load()
    chars = [c for c in report["personal_outputs"] if sum(r["char"]==c for r in train)>=1]
    if not chars:
        return
    sheet = Image.new("RGB",(720,64+120*len(chars)),"white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("simhei.ttf",18)
    for x,label in zip((18,112,265,414,551),("目标","自由生成","同字引导","实采参考","引导后识别")):
        draw.text((x,16),label,font=font,fill="#16544b")
    records = {}
    styles = bank(train,"1.5")[torch.tensor(meta["groups"],device=DEVICE)]
    for i,c in enumerate(chars):
        examples = [r for r in train if r["char"]==c]
        free = report["personal_outputs"][c]
        path = checked(src/f"step{free['step']}.pt")
        if sha(path.read_bytes())!=report["hashes"][str(free["step"])]:
            raise ValueError("changed checkpoint")
        net.load_state_dict(torch.load(path,map_location=DEVICE,weights_only=True),strict=False)
        target,keys = prototype(examples)
        candidates = guide(net,styles,batch([table[c]]*len(styles)),target)
        options = []
        for paths in candidates:
            pic = raster(paths,2.25)
            pred = ocr(255-pic)
            overlaps = assess(pic,examples)
            text = "".join(t for t,_ in pred)
            options.append(dict(img=pic.tolist(),ocr=text,paths=[p.tolist() for p in paths],
                                metrics=overlaps,training_keys=keys,step=free["step"]))
        best = max(options,key=lambda r:(r["ocr"]==c,r["metrics"][0]-.3*r["metrics"][1]))
        records[c] = best
        ref = min(examples,key=lambda r:r["line"])
        y = 56+i*120
        draw.text((27,y+32),c,font=font,fill="#163232")
        for x,a in zip((104,252,396),(free["img"],best["img"],ref["sample"])):
            sheet.paste(tile(a),(x,y))
        draw.text((585,y+34),best["ocr"] or "?",font=font,fill="#16544b")
        draw.text((505,y+78),str(ref["page"]),font=font,fill="#657372")
        print(c,len(keys),best["ocr"],best["metrics"])
    index_data(writer)
    sheet.save(dest/"guided.png")
    (dest/"guided.json").write_text(json.dumps(records,ensure_ascii=False),encoding="utf8")
    from .sdt_replay import replay
    replay(writer,trial)
    f = dest/"index.html"
    html = f.read_text(encoding="utf8")
    if 'src="guided.png"' not in html:
        html = html.replace("<h2>已学",'<h2>同字引导 · 仅限训练字</h2><p>按训练样本的轨迹引导提笔和落笔，优先合并笔段数一致的样本。只有一张适用时，直接用这一张引导。每步由 SDT 预测，在预测的不确定范围内向参考轨迹修正。这里明确用到了同字轨迹，不能据此判断写新字的能力。右边只展示一份实采。</p><img src="guided.png"><h2>已学')
        f.write_text(html,encoding="utf8")







    shortlist(dest)


def shortlist(dest):
    import json
    from .sdt_report import tile
    trial = json.loads((dest/"results.json").read_bytes())
    guided = json.loads((dest/"guided.json").read_bytes())
    picks = {}
    sheet = Image.new("RGB",(784,144*((len(guided)+6)//7)),"white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("simhei.ttf",16)
    for i,(c,r) in enumerate(guided.items()):
        free = trial["personal_outputs"][c]
        use = r["ocr"]==c and (free["ocr"]!=c or r["metrics"][0]>=.65)
        choice = r if use else free
        picks[c] = dict(method="guided" if use else "free",ocr=choice["ocr"],review="pending",
                        origin="generated",paths=choice["paths"])
        x,y = (i%7)*112,(i//7)*144
        sheet.paste(tile(choice["img"]),(x,y))
        draw.text((x+11,y+105),c+(" · 引导" if use else " · 自由"),font=font,fill="#17564e")
    sheet.save(dest/"shortlist.png")
    (dest/"shortlist.json").write_text(json.dumps(picks,ensure_ascii=False),encoding="utf8")
    f = dest/"index.html"
    html = f.read_text(encoding="utf8")
    if 'src="shortlist.png"' not in html:
        section = '<h2>已学字候选</h2><p>优先保留识别相符的版本。自由生成和同字引导都相符时，引导图在训练样本上的墨迹覆盖达到 0.65 才优先使用。仍需人工复核。</p><img src="shortlist.png">'
        html = html.replace("<h2>同字引导",section+"<h2>同字引导")
        f.write_text(html,encoding="utf8")
    return picks


if __name__=="__main__":
    import sys
    run(*sys.argv[1:])
