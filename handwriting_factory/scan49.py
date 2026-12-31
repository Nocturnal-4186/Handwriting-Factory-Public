"""Inventory red pen runs, including straight-segment starts missing from 4.5."""
import json
import numpy as np
import cv2 as cv
from PIL import Image, ImageDraw
from .study45 import source
from .factory import folder
from .sdt_samples import path_centers


def red(s):
    c = s.get('fill')
    return (c and len(c)==3 and c[0]>.65 and max(c[1:])<.15
            and len(s['items'])>=3 and all(t[0] in ('c','l') for t in s['items']))


def scan(writer):
    root,doc = source(writer)
    dest = folder(root.parent,'eval49')
    runs = []
    counts = [0,0]
    for page in doc:
        paths = [s for s in page.get_cdrawings() if red(s)]
        mask = np.zeros((int(page.rect.height*2)+2,int(page.rect.width*2)+2),np.uint8)
        small = []
        for s in paths:
            line = s['items'][0][0]=='l'
            counts[int(line)] += 1
            x,y,r,b = s['rect']
            if max(r-x,b-y)>36:
                continue
            cv.rectangle(mask,(int(x*2),int(y*2)),(int(r*2),int(b*2)),255,-1)
            small.append(s)
        _,labels,stats,_ = cv.connectedComponentsWithStats(cv.dilate(mask,np.ones((5,12),np.uint8)))
        bins = {}
        for s in small:
            x,y,r,b = s['rect']
            if 0<=y+b<labels.shape[0] and 0<=x+r<labels.shape[1]:
                bins.setdefault(labels[int(y+b),int(x+r)],[]).append(s)
        for k,items in bins.items():
            x,y,w,h,_ = stats[k]
            if not (k and 14<h<66 and h*.8<w<12*h and len(items)>=2
                    and any(s['items'][0][0]=='l' for s in items)):
                continue
            runs.append([page.number+1,[s['seqno'] for s in items],
                         [(path_centers(s)*2-[x,y]).round(2).tolist() for s in items]])
    doc.close()
    print(len(runs),counts)
    (dest/'inventory.json').write_text(json.dumps(dict(counts=counts,runs=runs)),encoding='utf8')
    for start in range(0,len(runs),180):
        sheet = Image.new('L',(1440,1200),255)
        draw = ImageDraw.Draw(sheet)
        for i,(_,_,parts) in enumerate(runs[start:start+180]):
            x,y = i%9*160,i//9*60
            draw.text((x,y),str(start+i),fill=0)
            scale = min(125/np.concatenate(parts)[:,0].max(),54/np.concatenate(parts)[:,1].max())
            for part in parts:
                pts = np.asarray(part)*scale+[x+30,y]
                draw.line(list(map(tuple,pts)),fill=0,width=2)
        sheet.save(dest/f'page{start}.png')


if __name__=='__main__':
    import sys
    scan(sys.argv[1])
