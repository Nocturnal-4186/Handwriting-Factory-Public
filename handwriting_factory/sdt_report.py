"""Compare matched SDT outputs and record the locked test separately from tuning."""
import json
import re
from html import escape

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .factory import checked, read
from .sdt_trial import (DEVICE, DIGEST, bank, batch, engine, evaluate, index_data, load,
                        select, sha, summary)


def rank(item):
    s = item["stats"]
    overlap,gap = s["mean"]
    return s["correct"]+.9*overlap-.45*gap


def tile(img):
    return Image.fromarray(np.array(img,dtype="uint8")).resize((104,104),Image.Resampling.LANCZOS)


def render(dest,chars,plain,trained,refs):
    sheet = Image.new("RGB",(720,72+120*len(chars)),"white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("simhei.ttf",18)
    for x,label in zip((20,130,268,412,562),("目标","原始 SDT","个人微调","实采参考","识别 前 / 后")):
        draw.text((x,20),label,font=font,fill="#16544b")
    for i,c in enumerate(chars):
        y = 62+120*i
        draw.text((30,y+34),c,font=ImageFont.truetype("simhei.ttf",28),fill="#163232")
        for x,data in zip((118,255),(plain,trained)):
            sheet.paste(tile(data[c]["img"]),(x,y))
        if refs[c]:
            sheet.paste(tile(refs[c][0]["sample"]),(396,y))
            draw.text((503,y+76),str(refs[c][0]["page"]),font=font,fill="#657372")
        label = " / ".join(d[c]["ocr"] or "?" for d in (plain,trained))
        draw.text((575,y+40),label,font=font,fill="#08664c" if trained[c]["ocr"]==c else "#b74329")
        draw.line((15,y+110,703,y+110),fill="#e2e7e6")
    sheet.save(dest)


def serial(data):
    return {c:{**r,"img":np.asarray(r["img"]).tolist()} for c,r in data.items()}


def run(writer,trial):
    if not re.fullmatch("[0-9a-f]{32}",trial):
        raise ValueError("trial id")
    torch.set_num_threads(4)
    root,rows,cfg,table = index_data(writer)
    dest = checked(root/trial)
    log = json.loads(read(dest/"training.json",1000000))
    dev = json.loads(read(dest/"dev.json",20000000))
    train = select(rows)
    if (log["base"]!=DIGEST or log["writer"]!=writer
            or log["samples"]!=[r["key"] for r in train]):
        raise ValueError("wrong experiment")
    winner = max((r for r in dev if r["step"]),key=rank)
    mode,step = winner["mode"],winner["step"]
    before = next(r for r in dev if r["step"]==0 and r["mode"]==mode)
    seen = "".join(sorted({r["char"] for r in train}))[:3]
    unseen = cfg["test"]
    extra = "".join(c for c in sorted(table) if c not in {r["char"] for r in rows} and c not in unseen)[:4]
    if not seen or not extra:
        raise ValueError("need training characters and unseen template characters for this report")
    assert not set(unseen+extra)&{r["char"] for r in train}
    assert not set(unseen)&set(winner["results"])
    chars = unseen+seen+extra
    style = bank(train,mode)
    content = batch([table[c] for c in chars])
    ocr = engine()
    net = load()
    args = style,log["groups"],content,chars,ocr,rows
    path = checked(dest/f"step{step}.pt")
    lock = dict(base=DIGEST,step=step,lift_bias=winner.get("bias",0.),mode=mode,sha256=sha(path.read_bytes()),test=unseen)
    with (dest/"locked.json").open("x",encoding="utf8") as f:
        json.dump(lock,f,ensure_ascii=False)
    plain = evaluate(net,*args)
    state = torch.load(path,map_location=DEVICE,weights_only=True)
    params = dict(net.named_parameters())
    with torch.no_grad():
        for k,v in state.items():
            if not v.isfinite().all():
                raise ValueError("bad weights")
            params[k].copy_(v)
    net.lift_bias = lock["lift_bias"]
    trained = evaluate(net,*args)
    index_data(writer)
    report = dict(**lock,writer=writer,base_outputs=serial(plain),personal_outputs=serial(trained))
    refs = {c:sorted([r for r in rows if r["char"]==c],key=lambda r:r["line"])
            for c in chars+"".join(winner["results"])}
    parts = []
    for name,label,subset in [("test","新留出字",unseen),("seen","学过的字",seen),("new","新字试写",extra)]:
        values = [summary({c:d[c] for c in subset}) for d in (plain,trained)]
        report[name] = values
        print(name,values)
        render(dest/(name+".png"),subset,plain,trained,refs)
        parts.append(f'<h2>{label}</h2><p>识别相符 {values[0]["correct"]}/{len(subset)} → {values[1]["correct"]}/{len(subset)}</p><img src="{name}.png">')
    render(dest/"development.png",list(winner["results"]),before["results"],winner["results"],refs)
    (dest/"results.json").write_text(json.dumps(report,ensure_ascii=False),encoding="utf8")
    scores = "".join(f'<tr><td>{r["mode"]}</td><td>{r["step"]}</td><td>{r.get("bias",0.)}</td><td>{r["stats"]["correct"]}/{r["stats"]["count"]}</td><td>{r["stats"]["mean"][0]:.3f}</td><td>{r["stats"]["mean"][1]:.3f}</td></tr>' for r in dev)
    a,b = report["test"]
    html = f"""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
    <title>SDT · {escape(writer)}的个人笔迹实验</title>
    <style>body{{font:16px/1.8 'Microsoft YaHei',sans-serif;max-width:810px;margin:30px auto;padding:0 18px;color:#143735;background:#f4f6f4}}h1,h2{{line-height:1.4}}h2{{margin-top:40px}}img{{display:block;max-width:100%;border-radius:10px}}a{{color:#126554}}td,th{{padding:6px 12px;text-align:left}}table{{background:white;width:100%;font-size:14px}}small{{color:#586563}}</style>
    <small>HANDWRITING FACTORY　 /　 4.6　 /　 本机研究</small>
    <h1>{escape(writer)}的字形与连笔</h1>
    <p>SDT 中文预训练模型 · {len(train)} 张参考 · {len(set(r['char'] for r in train))} 个训练字 · 微调 {step} 步 · 提笔偏置 {lock["lift_bias"]}</p>
    <p>两栏使用同一批个人参考，左栏为原权重，右栏额外学习从红色矢量笔迹估计的轨迹并校准提笔。每字生成三次，按识别与候选间一致性选择，不用实采答案挑图。页码在实采图旁。</p>
    <p><a href="replay.html">逐笔回放生成轨迹，切换同字实采样本 →</a></p>{parts[0]}
    <p>留出组未参与训练和版本选择。两像素容差内的墨迹覆盖率 {a['mean'][0]:.3f} → {b['mean'][0]:.3f}，最大连通墨迹占比与实采的差距 {a['mean'][1]:.3f} → {b['mean'][1]:.3f}，后者越小越好。两项都无法验证真实笔顺。样本少，不能据此认定已复现个人风格。</p>
    {parts[1]}<p>训练内样本只检查拟合，不计入新字测试。</p>
    {parts[2]}<p>没有实采答案，仅检查可读性。</p>
    <h2>开发对照与版本选择</h2><img src="development.png">
    <p>先比较原图和多种线宽，再在同一输入下微调。优先选开发字识别相符数较多的版本，再比较笔画覆盖和连通情况。</p>
    <table><tr><th>参考输入</th><th>步数</th><th>提笔偏置</th><th>识别</th><th>覆盖</th><th>连通差距</th></tr>{scores}</table>
    <p><a href="results.json">逐字数据与生成轨迹</a> · <a href="training.json">训练记录</a> · <a href="../traces.png">全部候选与估计轨迹</a></p>
    <p>全部生成结果待复核。PDF 矢量片段顺序仅作估计，未采集书写时间和压力。实采库未改动。</p></html>"""
    (dest/"index.html").write_text(html,encoding="utf8")
    from .sdt_replay import replay
    replay(writer,trial)
    print(dest,lock)


if __name__=="__main__":
    import sys
    run(*sys.argv[1:])


