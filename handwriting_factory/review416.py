"""Compare a known-only run with the previous free output on identical sources."""
import re
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .factory import checked
from .ink48 import paint
from .study411 import digest, load_json
from .study414 import dataset
from .sdt_samples import sha


def run(writer, prior, current):
    if not all(re.fullmatch('[a-f0-9]{32}',v) for v in (prior,current)):
        raise ValueError('invalid run')
    root,_,refs,_,_ = dataset(writer)
    old = load_json(checked(root/prior),'flow.json')
    out = checked(root/current)
    plan = load_json(out,'plan.json')
    result = load_json(out,'results.json')
    if (plan['writer']!=writer or old['writer']!=writer or plan['snapshot']!=root.name
            or result['plan']!=digest(plan) or plan['role']!='known-only'):
        raise ValueError('invalid comparison')
    latest = result['runs']['600']
    if sha(checked(out/'step600.pt').read_bytes())!=latest['hash']:
        raise ValueError('weights changed')
    focus = plan['focus']
    sheet = Image.new('RGB',(844,156+len(focus)*210),'#edf4f1')
    draw = ImageDraw.Draw(sheet)
    main = ImageFont.truetype('msyhbd.ttc',28)
    text = ImageFont.truetype('msyh.ttc',18)
    draw.text((22,15),'4.16   /   字形结构复查',font=main,fill='#163e38')
    draw.text((24,63),'展示本次训练内样本。生成时只输入标准字形，未提供同字笔迹。',font=text,fill='#456562')
    for j,label in enumerate(('本人原稿','4.15 快写自由','4.16 已学字')):
        draw.text((215+j*248,118),label,font=text,fill='#175146',anchor='mm')
    for i,c in enumerate(focus):
        r, = [r for r in refs if r['char']==c]
        entry, = [v for v in old['entries'] if v['source']==r['source_id']]
        if entry['sample']!=r['sample'] or plan['ids'][plan['train'].index(c)]!=r['source_id']:
            raise ValueError('different reference')
        top = 145+i*210
        draw.rounded_rectangle((12,top,832,top+200),radius=14,fill='white')
        draw.text((52,top+75),c,font=main,fill='#173e39',anchor='mm')
        draw.text((52,top+120),str(r['page'])+' 页',font=text,fill='#56716d',anchor='mm')
        images = [np.array(r['sample'],np.uint8)]
        for strokes in (entry['free']['strokes'],latest['strokes'][c]):
            images.append(paint([np.asarray(s) for s in strokes],320))
        for j,img in enumerate(images):
            sheet.paste(Image.fromarray(img).resize((186,186),Image.Resampling.LANCZOS),
                        (122+j*248,top+7))
    with (out/'comparison.png').open('xb') as f:
        sheet.save(f,format='PNG')


if __name__=='__main__':
    run(*sys.argv[1:])
