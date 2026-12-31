"""Offline review with matched-width controls and all original crops."""
from collections import Counter
from html import escape
from io import BytesIO
import re
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .factory import checked, save
from .motion412 import crossing, sweep_profile
from .review411 import NAMES, estimate, tile
from .study412 import digest, load_json, source


LABELS = dict(prior='4.12', width='仅改笔宽', shape='再调字形', selected='4.13', fixed='新版轨迹用旧笔宽')
METRICS = [*NAMES, '单笔跨区幅度差', '单笔覆盖区域差', '墨量绝对误差', '宽高比对数误差',
           '生成墨量', '原稿墨量']
from .motion412 import LEFT_RIGHT as SIDES


def counts(items, refs):
    tally = Counter()
    for r in refs:
        c = r['char']
        if c in SIDES:
            expected = crossing(sweep_profile(r['points']))
            actual = crossing(sweep_profile(items[c]['paths']))
            tally['相符' if actual == expected else ('疑似误连' if actual else '疑似漏连')] += 1
    return tally


def summarize(report, versions):
    chars = list(report['scores']['prior'])
    arrays = {k:np.array([report['scores'][k][c] for c in chars]) for k in LABELS}
    a, b = arrays['prior'], arrays['selected']
    return dict(writer=report['writer'], origin='generated', review='pending',
                results=digest(report), characters=len(chars), samples=len(report['refs']),
                pages=len({r['page'] for r in report['refs']}),
                means={k:v.mean(0).tolist() for k,v in arrays.items()},
                intervals=[v.tolist() for v in estimate(a, b)],
                crossing={k:counts(v, report['refs']) for k,v in versions.items()},
                fallback=[c for c in chars if versions['selected'][c]['fallback']],
                coverage_better=int((b[:,1]>a[:,1]).sum()),
                coverage_worse=int((b[:,1]<a[:,1]).sum()),
                ink_better=int((b[:,11]<a[:,11]).sum()))


def verified(writer, trial):
    if not re.fullmatch('[a-f0-9]{32}', trial):
        raise ValueError('invalid run')
    root, doc = source(writer)
    doc.close()
    dest = checked(checked(root.parent/'eval413')/trial)
    meta, lock, pred, report = [load_json(dest, f+'.json')
                                for f in ('manifest','lock','predictions','results')]
    if (any(v['writer'] != writer for v in (meta,lock,pred,report))
            or digest(meta) != lock['manifest'] or digest(lock) != pred['lock']
            or digest(pred) != report['predictions'] or digest(report['refs']) != meta['blind']):
        raise ValueError('mismatched report')
    return dest, pred, report


def export(writer, trial):
    """Export both generated variants with the source candidate and real bitmap hash."""
    from .sdt_samples import sha
    dest, pred, report = verified(writer, trial)
    variants = pred['versions']
    chars = list(variants['prior'])
    for c in chars:
        if variants['prior'][c]['paths'] != variants['width'][c]['paths']:
            raise ValueError('width-only variant changed a path')
    output = dest/'generated'
    output.mkdir()
    records = []
    sheet = Image.new('RGB', (1320, 116+((len(chars)+2)//3)*128), '#eff3f1')
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype('msyh.ttc', 17)
    draw.text((20,12), '笔宽对照   /   4.13', '#133e3a', font=ImageFont.truetype('msyhbd.ttc', 28))
    draw.text((20,60), '从左到右为原稿、4.12、仅改笔宽、完整方案。青色底线标出仅改笔宽的版本。生成字待复核。', '#355954', font=font)
    for i,c in enumerate(chars):
        x,y = 12+(i%3)*435, 100+(i//3)*128
        draw.rounded_rectangle((x,y,x+423,y+120),radius=9,fill='white')
        draw.text((x+9,y+46),c,'#244f52',font=font)
        ref = next(r for r in report['refs'] if r['char']==c)
        images = [Image.fromarray(np.asarray(ref['sample'], np.uint8))]
        for name in ('prior','width','selected'):
            item = variants[name][c]
            image = Image.fromarray(np.asarray(item['image'], np.uint8))
            images.append(image)
            if name == 'prior':
                continue
            buf = BytesIO()
            image.save(buf, format='PNG')
            filename = f'{name}-U{ord(c):04X}.png'
            with (output/filename).open('xb') as stream:
                stream.write(buf.getvalue())
            records.append(dict(char=c, variant=name, file=filename, sha256=sha(buf.getvalue()),
                                family=item['family'], step=item['step'], bias=item['bias'],
                                fallback=item['fallback'], origin='generated', review='pending'))
        for j,image in enumerate(images):
            sheet.paste(image.resize((94,94), Image.Resampling.LANCZOS), (x+34+j*96,y+10))
        draw.line((x+232,y+110,x+314,y+110),'#13766a',width=3)
    save(output/'manifest.json', dict(writer=writer, predictions=digest(pred), records=records))
    with (dest/'width.png').open('xb') as f:
        sheet.save(f, format='PNG')


def render(writer, trial):
    dest, pred, report = verified(writer, trial)
    versions = pred['versions']
    summary = summarize(report, versions)
    refs, scores = report['refs'], report['scores']
    chars = list(scores['prior'])
    sheet = Image.new('RGB', (1320, 106+((len(chars)+3)//4)*124), '#eff3f1')
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype('msyh.ttc', 17)
    draw.text((20,12), '新字对照   /   4.13', '#133e3a', font=ImageFont.truetype('msyhbd.ttc', 28))
    draw.text((20,59), '每组从左到右为原稿、4.12、4.13。多份原稿见网页。生成字均待复核。', '#355954', font=font)
    cards = []
    for i,c in enumerate(chars):
        x,y = 12+(i%4)*327, 96+(i//4)*124
        draw.rounded_rectangle((x,y,x+314,y+114),radius=9,fill='white')
        draw.text((x+9,y+43),c,'#244f52',font=font)
        tiles, images = [], []
        for r in refs:
            if r['char'] == c:
                img = np.asarray(r['sample'], np.uint8)
                tiles.append(tile(img, r['points'], f"原稿 · 第 {r['page']} 页"))
                if not images:
                    images.append(img)
        for name in ('prior','selected'):
            v = versions[name][c]
            img = np.asarray(v['image'], np.uint8)
            images.append(img)
            tiles.append(tile(img, v['paths'], LABELS[name]+(' · 回退' if v['fallback'] else '')))
        for j,img in enumerate(images):
            sheet.paste(Image.fromarray(img).resize((90,90), Image.Resampling.LANCZOS),
                        (x+34+j*92,y+12))
        a,b = scores['prior'][c],scores['selected'][c]
        cards.append(f'<article data-diff="{b[1]-a[1]}"><h3>{escape(c)}</h3><div>{"".join(tiles)}</div>'
                     f'<p>覆盖 {a[1]:.1%} → {b[1]:.1%}　连通差 {a[2]:.3f} → {b[2]:.3f}<br>'
                     f'墨量 {a[13]:.0f} → {b[13]:.0f}　原稿 {a[14]:.0f}</p></article>')
    rows = []
    low,high = summary['intervals']
    for i,label in enumerate(METRICS):
        arrow = '↑' if i<2 else ('↓' if i<13 else '')
        nums = ''.join(f'<td>{summary["means"][k][i]:.3f}</td>' for k in LABELS)
        rows.append(f'<tr><th>{label} {arrow}</th>{nums}<td>{low[i]:+.3f} 至 {high[i]:+.3f}</td></tr>')
    notes = []
    for name in ('prior','selected'):
        v = summary['crossing'][name]
        notes.append(f'{LABELS[name]} 疑似误连 {v["疑似误连"]} 张，疑似漏连 {v["疑似漏连"]} 张。')
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>4.13 新字对照</title>
<style>
body{{margin:auto;padding:22px;max-width:1220px;background:#eff3f1;color:#163f39;font:16px/1.65 "Microsoft YaHei",sans-serif}}
header{{padding:20px 28px;background:#16423e;color:white;border-radius:14px}}h1,h3{{margin:0}}p{{margin:8px 0}}
main{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,530px),1fr));gap:14px;margin-top:16px}}
article{{background:white;padding:16px;border-radius:12px;break-inside:avoid}}h3{{font-size:24px}}
article div{{display:flex;flex-wrap:wrap}}figure{{margin:0;flex:1;min-width:104px;text-align:center}}
img,svg{{width:100%;max-width:138px;display:block;margin:auto}}figcaption,article p{{font-size:14px;color:#41645e}}
section{{overflow:auto}}table{{width:100%;background:white;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}}
th,td{{text-align:right;padding:7px 10px;border-bottom:1px solid #d9e5df}}th:first-child{{text-align:left}}
td:nth-child(5){{font-weight:bold;background:#daf0e7}}button{{font:inherit;color:white;background:#18615a;padding:6px 18px;border:0;border-radius:8px;cursor:pointer}}
</style><header>HANDWRITING FACTORY　/　4.13　/　本机实验<h1>新字的笔宽与字形</h1>
<p>{len(chars)} 字 · {len(refs)} 张原稿 · {summary['pages']} 页。覆盖率上升 {summary['coverage_better']} 字，下降 {summary['coverage_worse']} 字。墨量更接近原稿 {summary['ink_better']} 字。</p></header>
<h2>同一批候选，分步比较</h2><p>逐字平均后等权汇总。先换笔宽，再调整字形，最后允许改选较短轨迹。识别不相符时退回 4.12，最终回退 {len(summary['fallback'])} 字。最后一组把最终轨迹按原笔宽重画，不再筛选。</p>
<section><table><tr><th>指标</th>{''.join(f'<th>{v}</th>' for v in LABELS.values())}<th>4.13 减 4.12 的 95% 区间</th></tr>{''.join(rows)}</table></section>
<p>差值按字配对重抽样 5,000 次，区间包含零时方向尚不确定。墨量按 64 × 64 灰度图折合满黑像素。识别已参与选字，不能代表独立正确率。</p>
<h2>单笔跨区</h2><p>左右结构共 {sum(v.values())} 张。{''.join(notes)}按字宽 27% 至 63% 的单笔跨度估计，横画也可能跨区。笔画相碰不能证明连写。</p>
<h2>逐字复核</h2><p>上排看墨迹，下排看路径，换色表示另起一段。PDF 路径只能估计笔段。所有生成字待复核。</p>
<button onclick="for(const e of document.querySelectorAll('article'))e.hidden=false">全部字</button>
<button onclick="for(const e of document.querySelectorAll('article'))e.hidden=Number(e.dataset.diff)>=0">仅看覆盖率下降</button>
<main>{''.join(cards)}</main></html>"""
    with (dest/'compare.png').open('xb') as f:
        sheet.save(f, format='PNG')
    with (dest/'index.html').open('x', encoding='utf8') as f:
        f.write(html)
    save(dest/'summary.json', summary)


if __name__ == '__main__':
    if sys.argv[1:2] == ['export']:
        export(*sys.argv[2:])
    else:
        render(*sys.argv[1:])
