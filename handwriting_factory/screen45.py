import cv2 as cv
import numpy as np
import re
import os
from .study45 import source,strokes,Path,json,hashlib
from .segment import _cuts

def engine():
    import onnxruntime as ort
    model=Path('models/rec45.onnx').read_bytes()
    expected = os.environ.get('HF_OCR_MODEL_SHA256', '')
    if not re.fullmatch(r'[0-9a-f]{64}', expected) or hashlib.sha256(model).hexdigest()!=expected:
        raise ValueError('OCR digest')
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=3
    s=ort.InferenceSession(model,opts,providers=['CPUExecutionProvider'])
    keys=['']+s.get_modelmeta().custom_metadata_map['character'].splitlines()+[' ']
    def read(im):
        h,w=im.shape
        a=cv.resize(255-im,(max(8,round(48*w/h)),48))
        x=np.pad(a,((0,0),(0,max(0,96-a.shape[1]))),constant_values=127)
        scores=s.run(None,{s.get_inputs()[0].name:np.tile(x.astype('f')/127.5-1,(1,3,1,1))})[0][0]
        ids=scores.argmax(1)
        return [(keys[j],float(scores[i,j])) for i,j in enumerate(ids) if j and (not i or ids[i-1]!=j)]
    return read

def groups(page):
    scale=5
    import pymupdf
    pix=page.get_pixmap(matrix=pymupdf.Matrix(scale,scale))
    rgb=np.frombuffer(pix.samples_mv,np.uint8).reshape(pix.height,pix.width,3)
    mask=cv.inRange(rgb,(135,0,0),(245,122,122))
    paths=[]
    for s in strokes(page):
        x,y,r,b=s['rect']
        paths.append(((round(x*scale),round(y*scale),round((r-x)*scale),round((b-y)*scale)),s['seqno']))
    small=cv.resize(mask,None,fx=.25,fy=.25,interpolation=cv.INTER_AREA)
    _,_,stats,_=cv.connectedComponentsWithStats(cv.dilate(small,np.ones((4,7),np.uint8)))
    for x,y,w,h,_ in stats[1:].tolist():
        if not (9<=h<=34 and .7*h<w<13*h):continue
        left,top=max(0,x*4),max(0,y*4)
        roi=mask[top:(y+h)*4,left:(x+w)*4]
        u,v,a,b=cv.boundingRect(roi)
        if b<23 or a<24: continue
        yield left+u,top+v,roi[v:v+b,u:u+a],paths

def screen(page,read,root):
    rows=[]
    for k,(x,y,im,paths) in enumerate(groups(page)):
        if sum(x<=a+d/2<x+im.shape[1] and y<=b+e/2<y+im.shape[0] for (a,b,d,e),n in paths)<3:continue
        chars=read(np.pad(im,5))
        if not chars or not any(re.fullmatch('[一-鿿]',c) and p>.83 for c,p in chars):continue
        cuts=_cuts(im>0,[c for c,p in chars])
        stem=f'{page.number+1}-{k}'
        cv.imencode('.png',255-im)[1].tofile(root/(stem+'.png'))
        for (c,p),lo,hi in zip(chars,cuts,cuts[1:]):
            if not re.fullmatch('[一-鿿]',c) or p<.83: continue
            i,j,w,h=cv.boundingRect(im[:,lo:hi])
            if not (23<=h<=110 and .57*h<w<1.55*h):continue
            patch=im[j:j+h,lo+i:lo+i+w]
            if not .07<patch.mean()/255<.48:continue
            l,t=x+lo+i,y+j
            boxes=[(a,b,d,e,n) for (a,b,d,e),n in paths if a<l+w and a+d>l and b<t+h and b+e>t]
            if len(boxes)<3 or any(a<l-2 or a+d>l+w+2 or b<t-2 or b+e>t+h+2 for a,b,d,e,n in boxes):continue
            single=read(np.pad(patch,8))
            if len(single)!=1 or single[0][0]!=c or single[0][1]<.8:continue
            rows.append(dict(char=c,page=page.number+1,line=stem,text=''.join(z for z,_ in chars),
                             box=[l,t,w,h],offset=[lo+i,j],paths=[n for *_,n in boxes],
                             confidence=[p,single[0][1]]))
    return rows

if __name__=='__main__':
    import sys
    root,doc=source(sys.argv[1])
    from .factory import folder, checked
    out=folder(root,'red')
    out.mkdir(exist_ok=True)
    read=engine()
    counts=json.loads((root/'counts.json').read_bytes())
    for i in sorted(range(len(doc)),key=lambda i:-counts[i]):
        path=out/f'{i+1}.json'
        if counts[i]<3 or path.exists():continue
        rows=screen(doc[i],read,out)
        path.write_text(json.dumps(rows,ensure_ascii=False),encoding='utf8')


