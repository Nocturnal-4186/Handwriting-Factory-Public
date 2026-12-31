"""Offline comparison of free trajectories with and without mixed references."""
from base64 import b64encode
from html import escape
from pathlib import Path
import re
import sys

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .factory import checked
from .ink48 import paint
from .study411 import load_json
from .study45 import source


def report(writer, first, second):
    root, doc = source(writer)
    doc.close()
    paths = [Path(v).resolve() for v in (first,second)]
    if paths[0].parent != paths[1].parent or any(
            not p.is_relative_to((root.parent/'eval414').resolve())
            or not re.fullmatch('[a-f0-9]{32}',p.name) for p in paths):
        raise ValueError('wrong snapshot')
    a,b = [load_json(checked(p),'flow.json') for p in paths]
    if a['writer'] != writer or b['writer'] != writer or a['runs'][1:] != b['runs'][1:]:
        raise ValueError('wrong writer or models')
    pairs = list(zip(a['entries'],b['entries'],strict=True))
    focus = ''.join(sorted({x['char'] for x, _ in pairs}))
    pairs.sort(key=lambda z:focus.find(z[0]['char']) if z[0]['char'] in focus else 99)
    labels = ['原稿','旧版自由','快写自由','混合自由','同字引导']
    sheet = Image.new('RGB',(930,84+len(pairs)*168),'#f1f5f3')
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype('msyh.ttc',19)
    bold = ImageFont.truetype('msyhbd.ttc',27)
    for j,label in enumerate(labels):
        draw.text((190+j*162,46),label,font=font,anchor='mm',fill='#185345')
    html = []
    counts = []
    for i,(x,y) in enumerate(pairs):
        if x['source'] != y['source'] or x['guided'] != y['guided']:
            raise ValueError('different examples')
        c = escape(x['char'])
        top = 84+168*i
        draw.rounded_rectangle((8,top,922,top+160),radius=12,fill='white')
        draw.text((48,top+60),c,font=bold,anchor='mm',fill='#185345')
        draw.text((48,top+100),str(x['page'])+' 页',font=font,anchor='mm',fill='#61726c')
        imgs = [np.array(x['sample'],np.uint8),np.array(x['previous']['image'],np.uint8)]
        modes = [x['free'],y['free'],x['guided']]
        imgs.extend(paint([np.asarray(s) for s in v['strokes']],256) for v in modes)
        nums = [len(x['original']),len(x['previous']['paths'])]+[len(v['strokes']) for v in modes]
        counts.append(nums)
        html.append(f'<article><strong>{c}<small>第 {x["page"]} 页</small></strong>')
        for j,img in enumerate(imgs):
            sheet.paste(Image.fromarray(img).resize((150,150),Image.Resampling.LANCZOS),
                        (115+162*j,top+5))
            data = b64encode(cv.imencode('.png',img)[1]).decode()
            html.append(f'<figure><img alt="{c} {labels[j]}" src="data:image/png;base64,{data}">'
                        f'<figcaption>{nums[j]} 段</figcaption></figure>')
        html.append('</article>')
    means = np.mean(counts,axis=0)
    print('mean strokes',means)
    header = ''.join(f'<b>{label}</b>' for label in labels)
    page = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>快写与牵丝 · 4.15</title>
    <style>body{{background:#eff4f1;color:#173f37;font:16px/1.7 'Microsoft YaHei',sans-serif;
    max-width:1120px;margin:32px auto;padding:0 3%}}article,nav{{display:grid;align-items:center;
    grid-template-columns:.65fr repeat(5,1fr);text-align:center}}article{{background:white;
    margin:10px 0;border-radius:16px;padding:12px 0}}nav{{position:sticky;top:0;background:#164d42;
    color:white;padding:12px 0;border-radius:8px}}strong{{font-size:28px}}small,figcaption{{display:block;
    font-weight:400;color:#657870;font-size:13px}}figure{{margin:0}}img{{width:96%;display:block;margin:auto}}
    article:hover{{outline:2px solid #93bdad}}main{{min-width:660px}}h1{{margin:4px 0}}
    @media print{{article{{break-inside:avoid}}nav{{position:static}}}}</style>
    <b>4.15　/　个人笔迹复测</b><h1>快写与牵丝</h1>
    <p>所示样本来自本次输入。每段表示从落笔到抬笔的一次连续书写。</p>
    <p>快写版增加长连笔样本的训练次数。混合版同时参考分笔更清楚的字。两版均排除同字和同页训练材料。
    最右列用到了同字原稿的走向、提笔和粗细信息，仅供比较。全部生成字待复核。</p>
    <p>按 {len(pairs)} 张原稿统计，平均每字连续运笔段数为原稿 {means[0]:.2f}、旧版 {means[1]:.2f}、
    快写版 {means[2]:.2f}、混合版 {means[3]:.2f}。段数不能直接代表速度或相似度。这批字已用于调整方法。</p>
    <main><nav><b>字样</b>{header}</nav>{''.join(html)}</main></html>"""
    dest = paths[1]
    with (dest/'index.html').open('x',encoding='utf8') as f:
        f.write(page)
    for name,img in [('comparison',sheet),('preview',sheet.crop((0,0,930,84+6*168)))]:
        with (dest/(name+'.png')).open('xb') as f:
            img.save(f,format='PNG')


if __name__=='__main__':
    report(*sys.argv[1:])
