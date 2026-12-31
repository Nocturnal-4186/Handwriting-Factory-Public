"""Render paired galleries and quantify high-frequency residuals."""
from pathlib import Path
import json
import re
import sys

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .factory import checked,save
from .ink48 import paint as previous_paint
from .review417 import png
from .sdt_samples import coverage,sha
from .smooth418 import inputs418,paint,isolate
from .study411 import load_json,digest
from .study45 import source


def variation(strokes):
    # Same target sampling, compare only within a pen-down segment.
    diffs = np.vstack([np.diff(s,n=2,axis=0) for s in strokes if len(s)>2])
    return [float(np.median(np.linalg.norm(diffs[:,:2],axis=1))),
            float(np.median(abs(diffs[:,2])))]


def run(writer,run_id):
    if not re.fullmatch('[a-f0-9]{32}',run_id):
        raise ValueError('invalid run')
    root,cfg,old,rows,_ = inputs418(writer)
    out = checked(root/run_id)
    def read(folder,items):
        plan = load_json(folder,'plan.json')
        res = load_json(folder,'results.json')
        if (plan['samples']!=digest(items) or res['plan']!=digest(plan)
                or plan['writer']!=writer or plan['snapshot']!=root.name
                or sha(checked(folder/'structure.pt').read_bytes())!=res['weights']):
            raise ValueError('wrong prediction source')
        return {r['source_id']:[np.asarray(s) for s in v]
                for r,v in zip(items,res['strokes'],strict=True)}
    prior = read(root/cfg['base'],old)
    latest = read(out,rows)
    cards,metrics = [],[]
    changes = [v['number'] for v in cfg['changes'] if v['paths']]
    focus = list(dict.fromkeys(changes + [r['number'] for r in rows if r['number'] not in changes][:3]))
    sheet = Image.new('RGB',(876,96+230*len(focus)),'#edf4f1')
    draw = ImageDraw.Draw(sheet)
    bold = ImageFont.truetype('msyhbd.ttc',23)
    font = ImageFont.truetype('msyh.ttc',17)
    for j,title in enumerate(('原稿','4.17','4.18')):
        draw.text((199+j*257,48),title,font=bold,fill='#194e42',anchor='mm')
    with source(writer)[1] as doc:
        for r in rows:
            before,after = prior[r['previous']],latest[r['source_id']]
            num = r['number']
            ref = np.asarray(r['sample'],np.uint8)
            if num in changes:
                page = {s['seqno']:s for s in doc[r['page']-1].get_cdrawings()}
                ref = isolate([page[k] for k in r['paths']],384)
            a,b = previous_paint(before,384),paint(after,384)
            cards.append(dict(c=r['char'],id=num,user=r['decision']=='user',page=r['page'],
                              v=r['variant'],ref=png(ref),prev=png(a),gen=png(b),
                              fixed=num in changes,fresh=num in focus))
            def score(im):
                return coverage(cv.resize(im,(64,64),interpolation=cv.INTER_AREA),
                                np.array(r['sample'],np.uint8))
            metrics.append(dict(number=num,old=variation(before),new=variation(after),
                                overlap=[score(a),score(b)],count=len(after)==len(r['paths'])))
            if num in focus:
                y=86+230*focus.index(num)
                draw.rounded_rectangle((8,y,868,y+219),12,fill='white')
                draw.text((46,y+91),r['char']+str(r['variant']+1),font=bold,anchor='mm',fill='#194e42')
                draw.text((46,y+128),'#'+str(num),font=font,anchor='mm',fill='#4f706b')
                for j,im in enumerate((ref,a,b)):
                    sheet.paste(Image.fromarray(im).resize((208,208),Image.Resampling.LANCZOS),
                                (95+257*j,y+6))
    cards.sort(key=lambda v:focus.index(v['id']) if v['id'] in focus else 999)
    html = Path(__file__).with_name('review417.html').read_text('utf8')
    with (out/'index.html').open('x',encoding='utf8') as f:
        f.write(html.replace('/*DATA*/null',json.dumps(cards,ensure_ascii=False).replace('<',r'\u003c')))
    with (out/'comparison.png').open('xb') as f:
        sheet.save(f,format='PNG')
    save(out/'metrics.json',dict(samples=metrics))
    common = [m for m in metrics if m['number'] not in changes]
    for key in ('old','new','overlap'):
        print(key,np.median([m[key] for m in common],axis=0))
    print('stroke mismatches',[m['number'] for m in metrics if not m['count']])


if __name__=='__main__':
    run(*sys.argv[1:])
