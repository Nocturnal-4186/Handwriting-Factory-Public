"""Offline visual review of all locked predictions, including unfavourable cases."""
from collections import Counter
from html import escape
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .motion412 import LEFT_RIGHT, crossing, sweep_profile
from .review411 import NAMES, estimate, mask, tile
from .study412 import digest, load_json, save, workspace


def crossing_counts(versions, refs):
    counts = {k:Counter() for k in versions}
    for ref in refs:
        c = ref['char']
        if c not in LEFT_RIGHT:
            continue
        expected = crossing(sweep_profile(ref['points']))
        for name, version in versions.items():
            predicted = crossing(sweep_profile(version[c]['paths']))
            key = ('跨区相符' if expected else '分开相符') if expected == predicted else (
                   '疑似误连' if predicted else '疑似漏连')
            counts[name][key] += 1
    return counts


def render(writer, trial):
    dest, meta = workspace(writer, trial)
    report = load_json(dest, 'results.json')
    pred = load_json(dest, 'predictions.json')
    lock = load_json(dest, 'lock.json')
    if (digest(pred) != report['predictions'] or digest(lock) != pred['lock']
            or digest(report['refs']) != meta['blind']
            or any(r['writer'] != writer for r in (report, pred, lock))):
        raise ValueError('changed report')
    scores, refs, versions = report['scores'], report['refs'], pred['versions']
    chars = list(scores['prior'])
    arrays = {k:np.array([bank[c] for c in chars]) for k, bank in scores.items()}
    a, b = arrays['prior'], arrays['selected']
    lower, upper = estimate(a, b)
    counts = crossing_counts(versions, refs)
    sources = Counter(item['family'] for item in versions['selected'].values())
    summary = dict(writer=writer, origin='generated', review='pending', results=digest(report),
                   characters=len(chars), samples=len(refs), families=sources,
                   means={k:v.mean(0).tolist() for k,v in arrays.items()},
                   intervals=[lower.tolist(), upper.tolist()], crossing=counts)
    labels = [*NAMES, '单笔跨区幅度差', '单笔覆盖区域差']
    rows = []
    for i, label in enumerate(labels):
        values = [v[:,i].mean() for v in (a, b)]
        rows.append(f'<tr><th>{label} {"↑" if i < 2 else "↓"}</th>'
                    f'<td>{values[0]:.3f}</td><td>{values[1]:.3f}</td>'
                    f'<td>{lower[i]:+.3f} 至 {upper[i]:+.3f}</td></tr>')
    sheet = Image.new('RGB', (1300, 122+((len(chars)+3)//4)*122), '#f3f3ed')
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype('msyh.ttc', 16)
    draw.text((24,14), f'留出复核　{len(chars)} 字 / {len(refs)} 张', '#134a47',
              font=ImageFont.truetype('msyhbd.ttc', 28))
    draw.text((24,60),'每组从左到右为原页、4.11、4.12。多份实采在网页中全部展示。生成字待复核。', '#465759', font=font)
    cards = []
    for i, c in enumerate(chars):
        x,y = 15+i%4*322,100+i//4*122
        draw.rounded_rectangle((x,y,x+312,y+114),radius=10,fill='white')
        draw.text((x+9,y+43),c,'#244f52',font=font)
        samples = [r for r in refs if r['char']==c]
        tiles = []
        imgs = []
        for r in samples:
            img = np.array(r['sample'], np.uint8)
            tiles.append(tile(img,r['points'],f"原页 {r['page']}"))
            if not imgs:
                imgs.append(img)
        for name,label in [('prior','4.11'),('selected','4.12')]:
            item = versions[name][c]
            img = mask(item)
            imgs.append(img)
            tiles.append(tile(img,item['paths'],label))
        for j,img in enumerate(imgs):
            sheet.paste(Image.fromarray(img).resize((88,88),Image.Resampling.LANCZOS),
                        (x+36+j*90,y+13))
        note = f'覆盖 {a[i,1]:.1%} → {b[i,1]:.1%}　连通差 {a[i,2]:.3f} → {b[i,2]:.3f}'
        cards.append(f'<article><h3>{escape(c)}</h3><div>{"".join(tiles)}</div><p>{note}</p></article>')
    with (dest/'compare.png').open('xb') as stream:
        sheet.save(stream,format='PNG')
    save(dest/'summary.json', summary)
    text = []
    for name, label in [('prior','4.11'),('selected','4.12')]:
        v = counts[name]
        text.append(f'{label} 疑似误连 {v["疑似误连"]} 张，疑似漏连 {v["疑似漏连"]} 张。')
    page = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>新字留出复核 · 4.12</title>
<style>
body{{background:#f3f3ed;color:#153f3e;max-width:1200px;margin:auto;padding:24px;font:16px/1.7 "Microsoft YaHei",sans-serif}}
header{{padding:22px 32px;background:#103e3d;color:white;border-radius:16px}}
h1,h3{{margin:0}}h3{{font-size:25px}}p{{margin:8px 0}}
table{{background:white;width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}
td,th{{border-bottom:1px solid #dee7e1;text-align:right;padding:6px}}th:first-child{{text-align:left}}
main{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,510px),1fr));gap:12px;margin-top:20px}}
article{{background:white;padding:18px;border-radius:12px;break-inside:avoid}}
div{{display:flex;flex-wrap:wrap;gap:8px}}figure{{margin:0;text-align:center;flex:1;min-width:91px}}
img,svg{{width:100%;max-width:144px;display:block;margin:auto}}
figcaption,article p{{font-size:14px;color:#536562}}
</style><header>HANDWRITING FACTORY　/　4.12　/　本机实验
<h1>新字留出复核</h1><p>{len(chars)} 个字，{len(refs)} 张原页裁片。生成结果均待复核。</p></header>
<h2>与 4.11 的同字对照</h2>
<p>先对同一个字的多份原稿取均值，再按字等权平均。区间按字配对重抽样 5,000 次，跨过零表示变化方向仍不确定。识别器参与了筛选，识别相符率不能代表独立正确率。</p>
<table><tr><th>指标</th><th>4.11</th><th>4.12</th><th>差值的 95% 区间</th></tr>{''.join(rows)}</table>
<h2>左右结构中的连续笔段</h2>
<p>共 {sum(counts['prior'].values())} 张。{''.join(text)}按整字宽度，从左侧 27% 以内一直写到右侧 63% 以外算跨区，反向也算。
横画也可能跨区，需要看图确认部件边界。</p>
<h2>原稿与生成笔迹</h2><p>上排看字，下排看轨迹。换色表示另起一段。原页轨迹由 PDF 填充路径估计，无法确定真实笔顺和笔压。</p>
<main>{''.join(cards)}</main></html>"""
    with (dest/'index.html').open('x', encoding='utf8') as f:
        f.write(page)
    print(summary)


if __name__ == '__main__':
    render(*sys.argv[1:])
