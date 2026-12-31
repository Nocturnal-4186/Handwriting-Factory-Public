"""Visually selected alternatives. The bottom sweep is an explicit rule."""
import re
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .factory import checked, save
from .flow415 import examples
from .ink415 import curves, learn, paint
from .study411 import digest, load_json
from .study45 import source


def simplify_dots(ink):
    dots = ink[-4:]
    if len(ink)<5 or any(s[:,1].min()<48 or len(s)>18 for s in dots):
        raise ValueError('missing four separate bottom dots')
    left,right = dots[0][:,0].min(),dots[-1][:,0].max()
    if right-left<20:
        raise ValueError('short span')
    t = np.linspace(0,1,45)
    y = np.mean(np.concatenate(dots)[:,1])
    line = np.c_[left+(right-left)*t,y+2.5-5*t+.45*np.sin(np.pi*t),
                 .48+1.25*np.sin(np.pi*t)**.6]
    return ink[:-4]+[line]


def run(writer, run_id, old, new, selections_path):
    if not re.fullmatch('[a-f0-9]{32}',run_id):
        raise ValueError('invalid run')
    root,rows,refs,_,_ = examples(writer,old,new)
    out = checked(root/run_id)
    report = load_json(out,'flow.json')
    mixed = report['runs'][0]
    if not re.fullmatch('[a-f0-9]{32}',mixed):
        raise ValueError('invalid run')
    plan = load_json(checked(root/mixed),'plan.json')
    data = load_json(root/mixed,'free60.json')
    if plan['sources']!=digest(refs) or data['plan']!=digest(plan) or plan['writer']!=writer:
        raise ValueError('different source')
    with source(writer)[1] as doc:
        pen = learn(doc,rows)
    sheet = Image.new('RGB',(920,568),'#eff5f2')
    draw = ImageDraw.Draw(sheet)
    normal = ImageFont.truetype('msyh.ttc',18)
    bold = ImageFont.truetype('msyhbd.ttc',24)
    draw.text((24,14),'快写复查   /   保留字形与省笔',font=bold,fill='#144c41')
    variants = {}
    selection = load_json(out, selections_path) if selections_path == 'variant-selections.json' else None
    if not isinstance(selection, list) or len(selection) != 2:
        raise ValueError('provide variant-selections.json in the local run folder: [[character,index],[character,index]]')
    for j,(c,i) in enumerate(selection):
        if not isinstance(c,str) or len(c)!=1 or type(i) is not int or i<0:
            raise ValueError('invalid local variant selection')
        record, = [v for v in report['entries'] if v['char']==c]
        ink = curves(data['choices'][c][i]['paths'],pen)
        final = simplify_dots(ink) if j else ink
        variants[c] = dict(index=i,rule=bool(j),strokes=[s.tolist() for s in final])
        labels = ['原稿','混合版自动选择','另选生成候选','规则辅助' if j else '同字引导']
        last = final if j else [np.array(s) for s in record['guided']['strokes']]
        images = [np.array(record['sample'],np.uint8),
                  paint([np.array(s) for s in record['free']['strokes']],224),
                  paint(ink,224),paint(last,224)]
        y = 60+j*224
        draw.text((32,y+112),c,font=bold,fill='#144c41')
        for k,(im,title) in enumerate(zip(images,labels)):
            x = 86+k*207
            draw.text((x+90,y+15),title,font=normal,fill='#185345',anchor='mm')
            sheet.paste(Image.fromarray(im).resize((180,180),Image.Resampling.LANCZOS),(x,y+34))
    draw.text((24,518),'第二个候选演示四点简写规则。候选经过看图挑选，不能计作盲测。',font=normal,fill='#31544d')
    save(out/'variants.json',dict(origin='generated',review='pending',mixed=mixed,step=60,variants=variants))
    with (out/'variants.png').open('xb') as f:
        sheet.save(f,format='PNG')


if __name__ == '__main__':
    run(*sys.argv[1:])
