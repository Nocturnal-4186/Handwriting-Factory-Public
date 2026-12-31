"""Choose among personal SDT checkpoints without using evaluation images."""
from collections import defaultdict
from pathlib import Path
from uuid import uuid4
import json
import re
import numpy as np
import torch
import cv2 as cv
from .factory import checked, read
from .sdt_trial import (DIGEST, DEVICE, index_data, load, bank, batch, engine, select,
                        infer, assess, summary, coverage, connected)
from .sdt_samples import sha
from .sdt_report import render, serial
from .sdt_replay import replay


def choose(items,examples):
    valid = [r for r in items if r["confidence"]>=.75]
    pool = valid or [r for r in items if r["confidence"]>0] or items
    def score(r):
        img = r["img"]
        med = np.mean([coverage(img,t["img"]) for t in pool])
        # Penalize an atypical single uninterrupted path and excessive pen lifts.
        n = len(r["paths"])
        regular = .04*min(3,n)-.05*max(0,n-6)
        if examples:
            hits,gap = assess(img,examples)
            likeness = hits-.18*gap
            regular = -.06*abs(n-np.median([len(s["paths"]) for s in examples]))
        else:
            likeness = -.35*abs(connected(img)-.72)
        return .32*r["confidence"]+.55*med+regular+.8*likeness
    return max(pool,key=score)


def run(writer,trial,chars):
    if not re.fullmatch("[0-9a-f]{32}",trial) or not re.fullmatch("[一-鿿]{1,32}",chars):
        raise ValueError("invalid arguments")
    chars = "".join(dict.fromkeys(chars))
    torch.set_num_threads(4)
    root,rows,cfg,table = index_data(writer)
    source_dir = checked(root/trial)
    training = json.loads(read(source_dir/"training.json",1000000))
    selected = select(rows)
    if (training["writer"]!=writer or training["base"]!=DIGEST
            or training["samples"]!=[r["key"] for r in selected]):
        raise ValueError("training set changed")
    dest = root/uuid4().hex
    dest.mkdir()
    print(dest,flush=True)
    model = load()
    ocr = engine()
    args = bank(selected,"1.5"),training["groups"],batch([table[c] for c in chars]),chars,ocr
    plain = infer(model,*args)
    options = defaultdict(list)
    hashes = {}
    for step,biases in [(6,[2.,2.6]),(12,[1.7,2.3,2.6]),(18,[1.3,2.3]),(24,[1.3,2.]),(30,[1.,1.7])]:
        file = checked(source_dir/f"step{step}.pt")
        hashes[step] = sha(file.read_bytes())
        state = torch.load(file,map_location=DEVICE,weights_only=True)
        if model.load_state_dict(state,strict=False).unexpected_keys:
            raise ValueError("mismatched parameters")
        for bias in biases:
            model.lift_bias = bias
            best = infer(model,*args)
            for c,r in best.items():
                options[c].append(dict(r,step=step,bias=bias))
            print(step,bias,sum(r["ocr"]==c for c,r in best.items()),flush=True)
    tuned = {c:choose(items,[s for s in selected if s["char"]==c]) for c,items in options.items()}
    index_data(writer)
    refs = {c:sorted([s for s in rows if s["char"]==c],key=lambda s:s["line"]) for c in chars}
    for data in (tuned,plain):
        for c,r in data.items():
            r["metrics"] = assess(r["img"],refs[c])
    report = dict(writer=writer,origin="generated",review="pending",base=DIGEST,source_trial=trial,
                  hashes=hashes,base_outputs=serial(plain),personal_outputs=serial(tuned))
    parts = []
    groups = defaultdict(str)
    for c in chars:
        label = "复测" if c in cfg["test"] else "已学" if any(r["char"]==c for r in selected) else "开发" if refs[c] else "新字"
        groups[label] += c
    for i,(label,subset) in enumerate(groups.items()):
        values = [summary({c:d[c] for c in subset}) for d in (plain,tuned)]
        report[label] = values
        print(label,values)
        render(dest/f"set{i}.png",subset,plain,tuned,refs)
        parts.append(f'<h2>{label} · {subset}</h2><p>识别相符 {values[0]["correct"]}/{len(subset)} → {values[1]["correct"]}/{len(subset)}</p><img src="set{i}.png">')
    (dest/"results.json").write_text(json.dumps(report,ensure_ascii=False),encoding="utf8")
    replay(writer,dest.name)
    html = f"""<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width">
<title>SDT · {writer}的手写实验</title><style>body{{font:16px/1.8 Microsoft YaHei,sans-serif;max-width:820px;margin:32px auto;padding:0 18px;background:#f4f6f4;color:#143735}}
img{{max-width:100%;border-radius:12px}}a{{color:#146958}}h2{{margin-top:36px}}.btn{{display:inline-block;padding:9px 18px;background:#17564e;color:white;text-decoration:none;border-radius:6px}}</style>
<small>HANDWRITING FACTORY　 /　 4.6　 /　 本机研究</small><h1>{writer} · 字形与连笔</h1>
<p>使用在真实中文手写轨迹上预训练的 SDT。原始模型和个人版使用相同的风格参考。个人版还用 {len(selected)} 张、{len(set(s["char"] for s in selected))} 个字的估计轨迹学习笔画与提笔位置。</p>
<a class=btn href="replay.html">逐笔回放 · 切换实采样本</a>
<p>每字比较 5 个微调阶段的 11 种设置，每种用 3 组参考。优先选识别相符、结构稳定的候选。已学字还按训练样本的笔画位置和提笔次数挑选，不能用来说明未见字效果。输出均待复核。</p>
{''.join(parts)}
<h2>如何看结果</h2><p>只显示本次已授权输入。图旁数字为页码。PDF 矢量片段提供了笔迹线索，实际笔顺、速度和压力未知。</p>
<p>复测字没有参与个人微调，也没有用同字实采挑图。由于已根据首次测试暴露的问题改过选字方法，复测不能视为全新盲测。新字没有实采对照。识别相符也可能有多笔、缺笔或个人风格偏差。</p>
<p><a href="../{trial}/index.html">首次留出测试和训练对照</a> · <a href="../traces.png">原笔迹与估计轨迹</a> · <a href="results.json">模型记录</a></p></html>"""
    (dest/"index.html").write_text(html,encoding="utf8")
    return dest


if __name__=="__main__":
    import sys
    run(*sys.argv[1:])
