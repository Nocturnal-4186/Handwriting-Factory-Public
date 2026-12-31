"""Compare both models against the same high-resolution, isolated PDF paths."""
from pathlib import Path
import json
import re
import sys
import cv2 as cv
import numpy as np
from PIL import Image,ImageDraw,ImageFont

from .factory import checked,save
from .review417 import png
from .sdt_samples import sha
from .smooth418 import inputs418,paint,isolate
from .study411 import load_json,digest
from .study45 import source


def normalize(im):
    y,x = np.where(im<128)
    center = np.array([x.min()+x.max(),y.min()+y.max()])/2
    size = im.shape[0]
    scale = .84*size/(max(np.ptp(x),np.ptp(y))+1)
    m = np.c_[np.eye(2)*scale,(size-1)/2-center*scale]
    return cv.warpAffine(im,m,(size,size),borderValue=255)


def errors(ref,im):
    a,b = ref<128,im<128
    def distance(mask,other):
        edge = mask.astype('uint8')-cv.erode(mask.astype('uint8'),np.ones((3,3),np.uint8))
        dt = cv.distanceTransform(1-edge,cv.DIST_L2,5)
        return dt[other & ~cv.erode(other.astype('uint8'),np.ones((3,3),np.uint8)).astype(bool)]
    deviation = np.r_[distance(a,b),distance(b,a)]
    return [float((a & b).sum()/(a | b).sum()),float(np.percentile(deviation,95))]


def run(writer,run_id):
    root,cfg,_,rows,_ = inputs418(writer)
    def read(key):
        if not re.fullmatch('[a-f0-9]{32}',key):
            raise ValueError('bad run')
        folder = checked(root/key)
        plan = load_json(folder,'plan.json')
        data = load_json(folder,'results.json')
        if (plan['writer']!=writer or plan['snapshot']!=root.name or plan['samples']!=digest(rows)
                or digest(plan)!=data['plan'] or plan['corrections']!=cfg
                or data['weights']!=sha(checked(folder/'structure.pt').read_bytes())):
            raise ValueError('mismatched data')
        return plan,data['strokes']
    plan,new = read(run_id)
    _,old = read(plan['previous'])
    out = root/run_id
    stats,cards = [],[]
    with source(writer)[1] as doc:
        for r,a,b in zip(rows,old,new,strict=True):
            page = {s['seqno']:s for s in doc[r['page']-1].get_cdrawings()}
            ref = isolate([page[k] for k in r['paths']],384)
            if not len(a)==len(b)==len(r['paths']):
                raise ValueError('lift changed')
            ref,prev,gen = map(normalize,[ref,paint(a,384),paint(b,384)])
            stats.append(dict(id=r['number'],char=r['char'],before=errors(ref,prev),after=errors(ref,gen)))
            cards.append(dict(c=r['char'],v=r['variant'],id=r['number'],page=r['page'],
                user=r['decision']=='user',fresh=r['number'] in {e['number'] for e in cfg.get('changes', [])},ref=png(ref),prev=png(prev),
                gen=png(gen),version='4.19'))
    for key in ('before','after'):
        print(key,np.median([s[key] for s in stats],axis=0))
    print('overlap improved',sum(v['after'][0]>v['before'][0] for v in stats))
    print('tail improved',sum(v['after'][1]<v['before'][1] for v in stats))
    print('largest misses',sorted(stats,key=lambda v:-v['after'][1])[:4])
    save(out/'metrics.json',dict(samples=stats))
    def sheet(group,name):
        im = Image.new('RGB',(858,82+len(group)*214),'#ecf3ee')
        draw = ImageDraw.Draw(im)
        font = ImageFont.truetype('msyhbd.ttc',22)
        for j,label in enumerate(('PDF 原稿','4.18','4.19')):
            draw.text((196+j*248,40),label,font=font,fill='#175246',anchor='mm')
        import base64
        for i,r in enumerate(group):
            y=74+i*214
            draw.rounded_rectangle((8,y,850,y+204),12,fill='white')
            draw.text((46,y+102),r['c']+str(r['v']+1),font=font,fill='#175246',anchor='mm')
            for j,k in enumerate(('ref','prev','gen')):
                pic = cv.imdecode(np.frombuffer(base64.b64decode(r[k]),np.uint8),0)
                im.paste(Image.fromarray(pic).resize((198,198),Image.Resampling.LANCZOS),(97+j*248,y+3))
        with (out/name).open('xb') as f:
            im.save(f,format='PNG')
    sheet([r for r in cards if r['fresh']],'comparison.png')
    sheet([r for r in cards if not r['fresh']][:8],'others.png')
    html=Path(__file__).with_name('review417.html').read_text('utf8')
    with (out/'index.html').open('x',encoding='utf8') as f:
        f.write(html.replace('/*DATA*/null',json.dumps(cards,ensure_ascii=False).replace('<',r'\u003c')))


if __name__=='__main__':
    run(*sys.argv[1:])
