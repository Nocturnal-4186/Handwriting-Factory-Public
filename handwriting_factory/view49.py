"""Local comparison and source review for the 4.9 pilot."""
import json
import re
import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont
from .factory import checked, read
from .study45 import source
from .radical49 import paint, path_centers


def export(writer,run):
    root,doc = source(writer)
    if not re.fullmatch('[a-f0-9]{32}',run):
        raise ValueError('invalid run')
    dest = checked(checked(root.parent/'eval49')/run)
    report = json.loads(read(dest/'report.json',50000000))
    if report['writer']!=writer or not re.fullmatch('[a-f0-9]{32}',report['prior']):
        raise ValueError('invalid report')
    prior = json.loads(read(checked(checked(root.parent/'eval48')/report['prior'])/'results.json',20000000))
    if prior['writer']!=writer:
        raise ValueError('invalid writer')
    trials = report['trials']
    best = max(trials,key=lambda t:(t['correct'],t['mean'][0]))
    old = trials[0]['items']
    chars = [c for c,v in best['items'].items() if v['changed']]
    print(chars, best['mean'])
    font = ImageFont.truetype('simhei.ttf',21)
    small = ImageFont.truetype('simhei.ttf',16)
    def chart(chars,name):
        im = Image.new('RGB',(660,62+151*len(chars)),'white')
        draw = ImageDraw.Draw(im)
        for x,t in zip([16,104,259,406,539],['字','原笔迹','4.8','4.9','覆盖率']):
            draw.text((x,18),t,font=font,fill='#225950')
        for i,c in enumerate(chars):
            y = 60+i*151
            new = best['items'][c]
            draw.line((0,y-3,660,y-3),fill='#d4ded8')
            draw.text((18,y+54),c,font=font,fill='black')
            ref = np.asarray(prior['unseen'][c]['reference'],np.uint8)
            for j,img in enumerate([ref]+[paint(list(map(np.array,r['strokes'])),136) for r in (old[c],new)]):
                im.paste(Image.fromarray(img).resize((136,136)),(65+147*j,y))
            a,b = old[c]['metrics'][0],new['metrics'][0]
            draw.text((534,y+39),f'{a:.1%}\n→ {b:.1%}',font=font,fill='#215b4c' if b>=a else '#a64323')
            if not new['ocr']:
                draw.text((534,y+98),'识别未通过',font=small,fill='#a64323')
        im.save(dest/name)
    chart(chars,'compare.png')
    chart(list(old),'all.png')
    sources = sorted(report['sources'],key=lambda r:r['part'])
    sheet = Image.new('RGB',(1200,142*((len(sources)+5)//6)),'white')
    draw = ImageDraw.Draw(sheet)
    for i,r in enumerate(sources):
        page = doc[r['page']-1]
        paths = {s['seqno']:s for s in page.get_cdrawings()}
        parts = [path_centers(paths[k]) for k in r['paths']]
        parts[0] = parts[0][r['start']:]
        xy = np.vstack(parts)
        l,t = xy.min(0)
        b,e = xy.max(0)
        sc = min(88/(b-l+3),88/(e-t+3))
        pix = page.get_pixmap(matrix=pymupdf.Matrix(sc,sc),clip=pymupdf.Rect(l-1,t-1,b+1,e+1))
        x,y = i%6*200,i//6*142
        sheet.paste(Image.frombytes('RGB',(pix.width,pix.height),pix.samples),(x,y+35))
        for p in parts:
            v = list(map(tuple,(p-[l,t])*sc+[x+99,y+39]))
            draw.line(v,fill='#174c44',width=2)
            if len(v)==1:
                u,w=v[0]
                draw.ellipse((u-1,w-1,u+1,w+1),fill='black')
        draw.text((x+3,y+6),f"{r['char']} · {r['part']}   P{r['page']}",font=small,fill='#235552')
    doc.close()
    sheet.save(dest/'sources.png')
    (dest/'selected.json').write_text(json.dumps(dict(writer=writer,origin='generated',review='pending',
         rule='max correct then coverage on reused development set',trial=best),ensure_ascii=False),encoding='utf8')
    html = """<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>偏旁与连笔 · 4.9</title><style>body{max-width:1100px;margin:32px auto;padding:0 4%;background:#f5f4ed;color:#183e38;font:16px/1.7 Microsoft YaHei,sans-serif}
img{display:block;width:min(100%,720px);margin:18px auto;border-radius:10px}button{border:1px solid #89a8a2;background:white;color:inherit;font:inherit;padding:6px 14px;border-radius:8px;cursor:pointer}button.active{background:#185448;color:white}nav{position:sticky;top:0;background:#f5f4ed;padding:9px 0}</style>
<small>HANDWRITING FACTORY　/　4.9　本机研究</small><h1>偏旁简写与连笔</h1>
<p>20 个未参与个人训练的字，平均笔画覆盖率 66.0% → 67.0%。对、速、加、线提高，过下降。加仍未识别。其余 15 字保留旧版。按这批字的复测结果选参，不能作独立盲测。</p>
<nav><button class=active>变化的 5 字</button> <button>全部 20 字</button> <button>原页与轨迹</button></nav>
<p id=caption>查看原笔迹、上一版与本轮生成候选。覆盖率反映笔画位置，不能代表个人相似度。</p><img src=compare.png alt="笔迹对照">
<script>const buttons=document.querySelectorAll('button'),img=document.querySelector('img'),cap=document.querySelector('#caption'),intro=cap.innerText;
buttons.forEach((b,i)=>b.onclick=()=>{buttons.forEach(x=>x.classList.toggle('active',x===b));img.src=['compare.png','all.png','sources.png'][i];img.style.maxWidth=i===2?'100%':'720px';img.style.width='100%';cap.innerText=i===2?'左边是原页局部，右边是提取的轨迹。37 个整字、45 个偏旁片段存在重叠。P 为页码，整表示整字。原页可能同时出现邻笔。':intro;window.scrollTo(0,0)})</script></html>"""
    (dest/'index.html').write_text(html,encoding='utf8')


if __name__=='__main__':
    import sys
    export(*sys.argv[1:])
