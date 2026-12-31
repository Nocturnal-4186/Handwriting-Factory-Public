"""Join frozen holdout predictions to the filtered historical gallery after evaluation."""
import json
from pathlib import Path
import re
import sys

from PIL import Image, ImageDraw, ImageFont

from .factory import checked
from .review417 import png
from .review419 import normalize
from .smooth418 import inputs418, isolate, paint
from .study411 import digest, load_json
from .study45 import source


def run(writer,trial,archive):
    if not all(re.fullmatch('[a-f0-9]{32}',v) for v in (trial,archive)):
        raise ValueError('invalid run')
    root,cfg,_,rows,_ = inputs418(writer)
    out = checked(root/trial)
    plan = load_json(out,'plan.json')
    selection = load_json(out,'selection.json')
    pred = load_json(out,'predictions.json')
    scores = load_json(out,'scores.json')
    by_id = {r['source_id']:r for r in rows}
    if (plan['writer']!=writer or plan['corrections']!=cfg or plan['snapshot']!=root.name
            or selection['plan']!=digest(plan) or pred['selection']!=digest(selection)
            or scores['predictions']!=digest(pred)):
        raise ValueError('different experiment')
    for ids,key in zip(plan['ids'],('train','dev','test'),strict=True):
        if digest([by_id[k] for k in ids])!=plan[key]:
            raise ValueError('different inventory')
    # Only the existing reference gallery is reused. No old personal weights.
    folder = checked(root/archive)
    old = load_json(folder,'plan.json')
    if old['writer']!=writer or old['snapshot']!=root.name or old['method']!='pdf-normal-ridge':
        raise ValueError('different archive')
    page = checked(folder/'index.html').read_text('utf8')
    records = json.loads(page.split('const rows=',1)[1].split(', $=',1)[0])
    cards = {c['id']:c for c in records}
    active = []
    for r in rows:
        card = cards[r['number']]
        if (card['c'],card['page'],card['v'])!=(r['char'],r['page'],r['variant']):
            raise ValueError('changed reference')
        active.append(dict(card,version='4.20'))
    by_num = {v['id']:v for v in active}
    tests = [by_id[key] for key in plan['ids'][2]]
    sheet = Image.new('RGB',(1248,74+((len(tests)+2)//3)*136),'#eaf2ef')
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype('msyhbd.ttc',18)
    for x in range(3):
        for i,label in enumerate(('原稿','微调前','微调后')):
            draw.text((x*416+104+i*122,34),label,font=font,anchor='mm',fill='#195348')
    with source(writer)[1] as doc:
        for i,r in enumerate(tests):
            c = r['char']
            paths = {s['seqno']:s for s in doc[r['page']-1].get_cdrawings()}
            images = [normalize(isolate([paths[k] for k in r['paths']],384))]
            for mode in ('baseline','adapted'):
                images.append(normalize(paint(pred['predictions'][mode][c],384)))
            by_num[r['number']].update(ref=png(images[0]),control=png(images[1]),test=png(images[2]))
            x,y=416*(i%3),66+136*(i//3)
            draw.rounded_rectangle((x+4,y,x+412,y+130),10,fill='white')
            draw.text((x+24,y+64),c,font=font,anchor='mm',fill='#195348')
            for j,img in enumerate(images):
                sheet.paste(Image.fromarray(img).resize((118,118),Image.Resampling.LANCZOS),
                            (x+45+j*122,y+6))
    with (out/'comparison.png').open('xb') as f:
        sheet.save(f,format='PNG')
    template = Path(__file__).with_name('review417.html').read_text('utf8')
    with (out/'index.html').open('x',encoding='utf8') as f:
        f.write(template.replace('/*DATA*/null',json.dumps(active,ensure_ascii=False).replace('<',r'\u003c')))


if __name__=='__main__':
    run(*sys.argv[1:])
