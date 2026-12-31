"""Known-character practice only. Each corrected source keeps its own pen schedule."""
from uuid import uuid4
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw
from .cloud_font import font as cjk_font

from .brush413 import fit_pen, nib, recognition, render
from .factory import checked, save
from .sdt_guided import guide
from .sdt_samples import coverage, sha
from .sdt_trial import DIGEST, DEVICE, bank, batch, engine, fixed_groups, infer, load, sequence
from .study411 import adapt, digest
from .study414 import dataset


def run(writer):
    torch.set_num_threads(4)
    torch.manual_seed(414)
    root, base, refs, chars, table = dataset(writer)
    training = base+[dict(r,role='train') for r in refs]
    dest = root/uuid4().hex
    dest.mkdir()
    print(dest,len(training),len(set(r['char'] for r in training)),flush=True)
    sources = [r['source_id'] for r in training]
    losses, hashes = adapt(dest,training,table,(24,48),single_end=True)
    plan = dict(writer=writer,snapshot=root.name,base=DIGEST,train=sources,
                samples=digest(training),losses=losses,hashes=hashes,role='known-only')
    save(dest/'training.json',plan)
    torch.cuda.empty_cache()
    net,ocr,pen = load(),engine(),fit_pen(training)
    checkpoint = checked(dest/'step48.pt')
    if sha(checkpoint.read_bytes())!=hashes['48']:
        raise ValueError('changed weights')
    weights = torch.load(checkpoint,map_location=DEVICE,weights_only=True)
    if net.load_state_dict(weights,strict=False).unexpected_keys:
        raise ValueError('wrong weights')
    groups = fixed_groups(base,3)
    styles = bank(base,'1.5')
    net.lift_bias = 1.7
    free = infer(net,styles,groups,batch([table[c] for c in chars]),chars,ocr)
    net.lift_bias = 0.
    style = styles[torch.tensor(groups,device=DEVICE)]
    def describe(paths):
        img = render(nib(paths,pen),.75)
        return dict(paths=[p.tolist() for p in paths],image=img.tolist(),
                    ocr=recognition(ocr,img),origin='generated',review='pending')
    results = []
    for r in refs:
        c = r['char']
        opts = guide(net,style,batch([table[c]]*len(groups)),sequence(r['points']))
        records = [describe(ps) for ps in opts]
        target = np.array(r['sample'],np.uint8)
        best = max(records,key=lambda v:coverage(np.array(v['image'],np.uint8),target))
        item = describe([np.asarray(p) for p in free[c]['paths']])
        results.append(dict(char=c,source=r['source_id'],page=r['page'],free=item,guided=best))
        print(c,r['page'],item['ocr'],best['ocr'],flush=True)
    save(dest/'practice.json',dict(writer=writer,training=digest(plan),origin='generated',
         review='pending',blind=False,results=results))
    preview(dest,results,refs)


def preview(dest,results,refs):
    sheet = Image.new('RGB',(1140,140+((len(refs)+1)//2)*156),'#edf3f1')
    draw = ImageDraw.Draw(sheet)
    font = cjk_font('msyh.ttc',17)
    bold = cjk_font('msyhbd.ttc',25)
    draw.text((22,14),'4.14   /   已学字练习',font=bold,fill='#15443d')
    draw.text((22,60),'右侧生成时沿用同字的起落笔位置和走向。橙点表示识别结果有出入，仍需复核。这组不计入新字成绩。',font=font,fill='#405e59')
    for x in (14,578):
        for j,label in enumerate(('原稿','自由生成','同字引导')):
            draw.text((x+157+155*j,105),label,font=font,fill='#20645c',anchor='mm')
    for i,(v,r) in enumerate(zip(results,refs,strict=True)):
        x,y=14+i%2*564,128+i//2*156
        draw.rounded_rectangle((x,y,x+549,y+144),radius=10,fill='white')
        draw.text((x+28,y+34),r['char'],font=bold,fill='#17483e')
        draw.text((x+14,y+82),f"{r['page']} 页",font=font,fill='#516462')
        for j,img in enumerate((r['sample'],v['free']['image'],v['guided']['image'])):
            left = x+95+j*155
            sheet.paste(Image.fromarray(np.asarray(img,np.uint8)).resize((124,124),Image.Resampling.LANCZOS),(left,y+10))
            if j and v[('free','guided')[j-1]]['ocr']!=r['char']:
                draw.ellipse((left+118,y+8,left+128,y+18),fill='#e17a21')
    with (dest/'practice.png').open('xb') as f:
        sheet.save(f,format='PNG')


if __name__=='__main__':
    run(sys.argv[1])
