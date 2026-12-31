"""Local-only gallery with per-form provenance and separate holdout controls."""
import base64
import json
from pathlib import Path
import re
import sys

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .expand417 import inventory, partition
from .factory import checked, save
from .ink48 import paint
from .sdt_samples import coverage, raster, sha
from .study411 import digest, load_json


def png(im):
    return base64.b64encode(cv.imencode('.png',im)[1]).decode('ascii')


def inspect_run(root,run,role,writer,train,evaluate):
    out = checked(root/run)
    plan = load_json(out,'plan.json')
    data = load_json(out,'results.json')
    if (plan['role']!=role or plan['writer']!=writer or plan['snapshot']!=root.name
        or plan['samples']!=digest(train) or data['plan']!=digest(plan)
        or plan['evaluate']!=[r['source_id'] for r in evaluate]
        or data['weights']!=sha(checked(out/'structure.pt').read_bytes())):
        raise ValueError('inconsistent experiment')
    return data


def run(writer,held,full,transfer=None):
    if not all(re.fullmatch('[a-f0-9]{32}',v) for v in (held,full,transfer or full)):
        raise ValueError('invalid run')
    from .intake414 import snapshot
    root,_,_ = snapshot(writer)
    plan = load_json(checked(root/full),'plan.json')
    root,rows,_,prior = inventory(writer,plan['prior'],plan['excluded'])
    train,test = partition(rows,prior)
    control = inspect_run(root,held,'held-out',writer,train,test)
    known = inspect_run(root,full,'known',writer,rows,rows)
    probes = {r['source_id']:(a,b) for r,a,b in zip(test,control['strokes'],control['control'],strict=True)}
    out = checked(root/(transfer or full))
    if transfer:
        experiment = load_json(out,'transfer.json')
        if (experiment['plan']!=digest(load_json(root/held,'plan.json'))
                or experiment['held']!=held or experiment['writer']!=writer):
            raise ValueError('unrelated transfer run')
    cards,stats,held_scores = [],[],[]
    show = ''.join(sorted({r['char'] for r in rows if not r['variant']}))[:24]
    sheet = Image.new('RGB',(1092,82+6*158),'#edf4f1')
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype('msyhbd.ttc',21)
    for i in range(4):
        for j,label in enumerate(('原稿','已学生成')):
            draw.text((99+273*i+110*j,43),label,font=font,fill='#1a4e43',anchor='mm')
    for r,strokes in zip(rows,known['strokes'],strict=True):
        ps = [np.asarray(s) for s in strokes]
        ref = np.asarray(r['sample'],np.uint8)
        img = paint(ps,192)
        def score(image):
            return coverage(cv.resize(image,(64,64),interpolation=cv.INTER_AREA),ref)
        c = r['char']
        card = dict(c=c,id=r['number'],page=r['page'],user=r['decision']=='user',
                    v=r['variant'],fresh=c not in prior,ref=png(ref),gen=png(img))
        stats.append(dict(number=r['number'],char=c,coverage=score(img),
                          correct_count=len(ps)==len(r['points'])))
        if r['source_id'] in probes:
            a,b = probes[r['source_id']]
            raw = paint([np.asarray(s) for s in a],192)
            base = raster([np.asarray(s) for s in b],5.4,192)
            card.update(test=png(raw),control=png(base))
            scores = [score(raw),score(base),score(img)]
            if transfer:
                item = experiment['results'][c]
                prediction = paint([np.asarray(s) for s in item['strokes']],192)
                card.update(transfer=png(prediction),ocr=item['ocr'])
                scores.append(score(prediction))
            held_scores.append(scores)
        if c in show and not r['variant']:
            i = show.index(c)
            x,y = 5+i%4*273,78+i//4*158
            draw.rounded_rectangle((x,y,x+263,y+147),10,fill='white')
            draw.text((x+21,y+74),c,font=font,fill='#214f45',anchor='mm')
            for k,pic in enumerate((ref,img)):
                sheet.paste(Image.fromarray(pic).resize((109,109),Image.Resampling.LANCZOS),
                            (x+39+k*110,y+19))
        cards.append(card)
    cards.sort(key=lambda r:(show.find(r['c']) if r['c'] in show else 999,r['c'],r['v']))
    html = Path(__file__).with_suffix('.html').read_text('utf8')
    with (out/'index.html').open('x',encoding='utf8') as f:
        f.write(html.replace('/*DATA*/null',json.dumps(cards,ensure_ascii=False).replace('<',r'\u003c')))
    with (out/'preview.png').open('xb') as f:
        sheet.save(f,format='PNG')
    means = np.mean(held_scores,axis=0).tolist()
    save(out/'metrics.json',dict(held=held,full=full,transfer=transfer,held_means=means,known=stats))
    print('holdout, SDT, known, optional transfer',means,'counts',sum(v['correct_count'] for v in stats))
    print('lowest',sorted(stats,key=lambda v:v['coverage'])[:5])


if __name__=='__main__':
    run(*sys.argv[1:])
