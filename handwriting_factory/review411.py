"""Local review of the locked evaluation. The answer key stays off the blind sheet."""
import base64
import random
import re
from html import escape

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .ink48 import dense
from .sdt_samples import raster
from .study411 import source, checked, load_json, digest, save
from .pen411 import evaluate, habit


NAMES = ['筛选识别相符','双向覆盖率','连通差','墨量分布差','笔段数误差',
         '最长段占比差','总长度误差','方向差','提笔位置差']


def estimate(old, new):
    diff = new-old
    rng = np.random.default_rng(411)
    samples = diff[rng.integers(0,len(diff),(5000,len(diff)))].mean(1)
    return np.percentile(samples,[2.5,97.5],axis=0)


def mask(v):
    return raster([np.asarray(p) for p in v['paths']], 2.4)


def inline(img):
    raw = cv.imencode('.png',img)[1]
    return 'data:image/png;base64,' + base64.b64encode(raw).decode()


def load_review(writer, trial):
    if not re.fullmatch('[a-f0-9]{32}',trial):
        raise ValueError('bad trial')
    root,doc = source(writer)
    doc.close()
    dest = checked(checked(root.parent/'eval411')/trial)
    report = load_json(dest,'results.json')
    pred = load_json(dest,'predictions.json')
    lock = load_json(dest,'lock.json')
    if (any(t['writer']!=writer for t in [report,pred,lock]) or
            digest(pred['versions'])!=report['predictions'] or pred['lock']!=digest(lock)):
        raise ValueError('invalid report')
    return dest,report,pred['versions'],lock


def reviewed(dest, report, versions):
    audit = load_json(dest, 'exclude-review.json')
    if digest(report) != audit['results']:
        raise ValueError('changed source')
    omit = {int(i) for i in audit['omit']}
    refs = [r for i,r in enumerate(report['refs']) if i not in omit]
    keep = {r['char'] for r in refs}
    if not keep or not omit.issubset(range(len(report['refs']))):
        raise ValueError('invalid exclusions')
    scores, filtered = {}, {}
    for k,bank in versions.items():
        filtered[k] = {c:v for c,v in bank.items() if c in keep}
        items = {c:dict(v,img=mask(v),habit=habit(v['paths'])) for c,v in filtered[k].items()}
        scores[k] = evaluate(items,refs)
    result = dict(report, refs=refs, scores=scores, audit=audit)
    file = dest/'reviewed.json'
    if not file.exists():
        save(file,result)
    elif digest(load_json(dest,file.name))!=digest(result):
        raise ValueError('different review already exists')
    return result,filtered


def sheet(dest, versions):
    # Shuffle and hide both the version and the character for recognition review.
    order = [(v,c) for v in versions for c in versions[v]]
    random.Random(411).shuffle(order)
    sheet = Image.new('L',(1000,110*((len(order)+9)//10)),255)
    draw = ImageDraw.Draw(sheet)
    for i,(v,c) in enumerate(order):
        x,y = i%10*100,i//10*110
        im = Image.fromarray(mask(versions[v][c])).resize((84,84),Image.Resampling.LANCZOS)
        sheet.paste(im,(x+8,y))
        draw.text((x+40,y+84),str(i+1),font_size=16,fill=128)
    sheet.save(dest/'blind.png')
    return order


def trace(paths):
    parts = []
    for i,p in enumerate(dense(paths)):
        xy = ' '.join(f'{x:.1f},{y:.1f}' for x,y in p)
        color = ['#10756a','#b44928','#305a9c','#844e96'][i%4]
        parts.append(f'<polyline points="{xy}" stroke="{color}"/>')
    return '<svg viewBox="0 0 64 64" fill="none" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">' + ''.join(parts) + '</svg>'


def tile(img, paths, label):
    return (f'<figure><img src="{inline(img)}" alt="{label}">{trace(paths)}'
            f'<figcaption>{label} · {len(paths)} 段</figcaption></figure>')


def render(writer, trial, mode='original'):
    dest,report,versions,lock = load_review(writer,trial)
    note = ''
    file = 'results.json'
    if mode=='reviewed':
        before = (len(versions['base']),len(report['refs']))
        report,versions = reviewed(dest,report,versions)
        note = (f'<p>本次原始留出共 {before[0]} 字 {before[1]} 张。评分后返回原页，剔除 {before[1]-len(report["refs"])} 张错标、存疑或混入邻笔的裁片。'
                '两版同时剔除，沿用锁定候选。此处是复核结果。</p>'
                '<a href="results.json">原始得分</a>　<a href="exclude-review.json">剔除原因</a>　')
        file = 'reviewed.json'
    elif mode!='original':
        raise ValueError('invalid review mode')
    refs = report['refs']
    if mode=='reviewed':
        for name in ('index.html','blind.png'):
            if (dest/name).exists() and not (dest/('raw-'+name)).exists():
                with (dest/('raw-'+name)).open('xb') as f:
                    f.write(checked(dest/name).read_bytes())
    sheet(dest,versions)
    scores = report['scores']
    chars = list(scores['base'])
    a,b = [np.array([scores[k][c] for c in chars]) for k in ('base','selected')]
    lo,hi = estimate(a,b)
    summary = []
    for i,label in enumerate(NAMES):
        old,new = a[:,i].mean(),b[:,i].mean()
        better = (new-old)*(1 if i<2 else -1)>0
        fmt = '.1%' if i<2 else '.3f'
        color = 'good' if better else ('bad' if new!=old else '')
        summary.append(f'<tr><td>{label} {"↑" if i<2 else "↓"}</td>'
                       f'<td>{old:{fmt}}</td><td class="{color}">{new:{fmt}}</td>'
                       f'<td>{lo[i]:+.3f} 至 {hi[i]:+.3f}</td></tr>')
    cards = []
    for i,c in enumerate(chars):
        examples = [r for r in refs if r['char']==c]
        u,v = [versions[k][c] for k in ('base','selected')]
        tiles = tile(mask(u),u['paths'],'旧版') + tile(mask(v),v['paths'],'本轮')
        for r in examples:
            tiles += tile(np.asarray(r['sample'],np.uint8),r['points'],f"原页 {r['page']}")
        delta = b[i]-a[i]
        note = '同一候选' if u['paths']==v['paths'] else ('覆盖提高' if delta[1]>0 else '覆盖未提高')
        cards.append(f"""<article data-gap="{delta[2]:.6f}" data-diff="{delta[1]:.6f}" data-err="{delta[4]:.6f}">
<h3>{escape(c)} <small>{note}</small></h3><div class="row">{tiles}</div>
<div>覆盖 {a[i,1]:.1%} → {b[i,1]:.1%}　连通差 {a[i,2]:.3f} → {b[i,2]:.3f}</div>
<div>笔段数误差 {a[i,4]:.2f} → {b[i,4]:.2f}　最长段占比差 {a[i,5]:.2f} → {b[i,5]:.2f}</div></article>""")
    stages = {'base':'旧版','adapt':'扩样微调','simplify':'简写','join':'连笔','motion':'方向与提笔'}
    rounds = []
    for key,name in stages.items():
        r = max((t for t in lock['trials'] if t['stage']==key),key=lambda t:t['score'])
        m = r['means']
        rounds.append(f'<tr><td>{name}</td><td>{m[1]:.1%}</td><td>{m[2]:.3f}</td><td>{m[4]:.2f}</td><td>{m[5]:.3f}</td></tr>')
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>个人简写与连笔 · 4.11</title><style>
body{background:#f3f2ec;color:#1f332f;font:16px/1.7 "Microsoft YaHei",sans-serif;max-width:1160px;margin:35px auto;padding:0 16px}
h1,h2,h3,p,figure{margin:0 0 .5em}h1{font-size:clamp(28px,4vw,42px)}h2{margin-top:1em}
header,article,details,table{background:white;border-radius:12px}header,article,details{padding:18px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:6px;border-bottom:1px solid #eeede8}
td:first-child,th:first-child{text-align:left}.good,a{color:#006957}.bad{color:#ac411b}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,480px),1fr));gap:14px}
.row{display:flex;flex-wrap:wrap;gap:7px}figure{text-align:center;font-size:13px}img,svg{width:clamp(83px,10vw,116px);display:block}
svg,.paths img{display:none}.paths svg{display:block}h3{font-size:26px}small{font-size:14px;font-weight:400;color:#647a73}
nav{background:#f3f2ec;position:sticky;top:0;padding:10px 0;display:flex;gap:12px;flex-wrap:wrap}
select,button{border:1px solid #9ab6af;border-radius:6px;padding:7px;font:inherit}button{background:#165647;color:white}summary{cursor:pointer}
@media(max-width:600px){table,article{font-size:13px}header,article,details{padding:10px}td,th{padding:3px}}
</style>"""
    html += f"""<header><small>HANDWRITING FACTORY　/　4.11　/　仅限本机研究</small><h1>个人简写与连笔</h1>
<p>{len(chars)} 个未见字 · {len(refs)} 张实采 · 字和页均与本轮拟合、调参隔离。先按原文语境核对字和笔段，再锁定生成策略。所有生成字待复核。</p>
{note}<a href="blind.png">无字标识读页</a>　<a href="{file}">逐字数据</a>　<a href="lock.json">开发记录</a></header>
<h2>独立留出结果</h2><table><thead><tr><th>指标</th><th>旧版</th><th>本轮</th><th>变化的 95% 区间</th></tr></thead><tbody>{''.join(summary)}</tbody></table>
<p>旧版沿用 4.10 补测的个人 SDT 候选，两版统一按 2.4 的线宽渲染。每字先平均实采，再按字等权。变化为本轮减旧版，按字有放回抽样 5,000 次，覆盖率和识别率的区间用小数表示。识别器参与筛选，识别相符不等于独立正确率。</p>
<details><summary>开发集上的多轮比较与指标说明</summary><table><tr><th>各轮最佳</th><th>覆盖</th><th>连通差</th><th>笔段差</th><th>最长段差</th></tr>{''.join(rounds)}</table>
<p>从 38 组中锁定“{stages[lock['selected']['stage']]}”。覆盖允许 2 像素偏差。连通差比较最大连通块的墨量占比。墨量分布比较 4×4 区域。笔段来自 PDF 填充片段，最长段以总路径长度为分母，总长以 54 像素为单位。方向按 12 档比较，提笔位置比较相邻段终点和起点所在的 3×3 分区。连通或长度接近也可能误连、缺笔。无法还原真实笔顺、速度和压力。</p></details>
<h2>逐字对照</h2><nav><button onclick="document.body.classList.toggle('paths')">切换墨迹 / 分段</button>
<select aria-label="排序" onchange="sortCards(this.value)"><option value="">原顺序</option><option value="gap">连通退步优先</option><option value="diff">覆盖退步优先</option><option value="err">笔段差改善优先</option></select>
<small>分段图按顺序循环换色，实采轨迹为估计。</small></nav><main>{''.join(cards)}</main>"""
    html += """<script>
const main=document.querySelector('main'), all=[...main.children];
function sortCards(k){const a=all.slice();if(k)a.sort((x,y)=>(x.dataset[k]-y.dataset[k])*(k==='gap'?-1:1));main.replaceChildren(...a)}
</script></html>"""
    (dest/'index.html').write_text(html, encoding='utf8')
    print(dest, 'intervals', np.round([lo,hi],4))


if __name__ == '__main__':
    import sys
    render(*sys.argv[1:])
