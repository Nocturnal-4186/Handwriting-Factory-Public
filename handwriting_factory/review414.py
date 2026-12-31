"""Review original snippets locally and inspect the corrected regression run."""
import json
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image, ImageDraw
from .cloud_font import font as cjk_font

from .factory import checked
from .intake414 import inventory
from .review411 import inline, mask
from .sdt_samples import sha
from .study411 import digest, load_json


def render(writer, run=None):
    dest, audit, records, rows = inventory(writer)
    cards = []
    for item, info in zip(records,audit['records'],strict=True):
        row = rows[item['id']][1]
        view = info['view']
        if (view['file']!=digest(item['id'])[:20]+'.png'
                or sha(checked(checked(dest/'context')/view['file']).read_bytes())!=view['sha256']):
            raise ValueError('context image changed')
        cards.append(dict(item, view=view, votes=info['votes'],
                          crop=inline(np.asarray(row['sample'],np.uint8))))
    payload = dict(audit=digest(load_json(dest,'audit.json')),cards=cards)
    html = Path(__file__).with_name('review414.html').read_text(encoding='utf8')
    html = html.replace('/*DATA*/null', json.dumps(payload,ensure_ascii=False).replace('<',r'\u003c'))
    output = dest/('review-'+sha(html.encode('utf8'))[:12]+'.html')
    if not output.exists():
        with output.open('x',encoding='utf8') as f:
            f.write(html)
    print(output)
    if run:
        if not re.fullmatch('[0-9a-f]{32}',run):
            raise ValueError('bad run')
        state = dict(writer=writer,audit=digest(audit),records=records)
        path = checked(checked(checked(dest/'snapshots')/digest(state))/run)
        comparison(path, records)


def comparison(path, records):
    plan = load_json(path,'plan.json')
    report = load_json(path,'results.json')
    pred = load_json(path,'predictions.json')
    if (report['predictions']!=digest(pred) or pred['plan']!=digest(plan)
            or plan['sources']!=digest(report['refs']) or plan['snapshot']!=path.parent.name):
        raise ValueError('unverified results')
    by_id = {r['id']:r for r in records}
    refs = report['refs']
    sheet = Image.new('RGB',(1280,148+((len(refs)+1)//2)*149),'#edf3f1')
    draw = ImageDraw.Draw(sheet)
    normal = cjk_font('msyh.ttc',17)
    bold = cjk_font('msyhbd.ttc',23)
    draw.text((24,14),'4.14   /   按确认后的字重新生成',font=cjk_font('msyhbd.ttc',29),fill='#113f3a')
    draw.text((24,62),f'共 {len(refs)} 张原稿、{len(plan["chars"])} 个字。对照使用相同的参考字，未使用旧个人权重。纠错复测，生成字待复核。',font=normal,fill='#365754')
    for x in (16,646):
        for j,title in enumerate(('原稿','微调前','12 步','24 步')):
            draw.text((x+180+124*j,109),title,font=normal,fill='#174b45',anchor='mm')
    for i,r in enumerate(refs):
        x,y=16+i%2*630,132+i//2*149
        item = by_id[r['source_id']]
        c = r['char']
        if item['status']!='user' or c!=item['char'] or c==item['original']:
            raise ValueError('not a confirmed correction')
        draw.rounded_rectangle((x,y,x+616,y+137),radius=11,fill='white')
        draw.text((x+14,y+20),f"#{item['number']} · {r['page']} 页",font=normal,fill='#51615d')
        draw.text((x+14,y+55),item['original']+' → '+c,font=bold,fill='#105d55')
        images = [np.array(r['sample'],np.uint8)]+[mask(pred['versions'][s][c]) for s in ('0','12','24')]
        for j,img in enumerate(images):
            sheet.paste(Image.fromarray(img).resize((112,112),Image.Resampling.LANCZOS),(x+124+j*124,y+12))
    with (path/'compare.png').open('xb') as f:
        sheet.save(f,format='PNG')


if __name__=='__main__':
    render(*sys.argv[1:])
