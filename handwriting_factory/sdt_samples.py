"""Prepare local SDT references and approximate trajectories from PDF paint paths."""
import hashlib
import json
import re
from pathlib import Path
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .factory import checked, folder, read
from .study45 import source


def sha(data):
    return hashlib.sha256(data).hexdigest()


def path_centers(path):
    # A pen sweep here is a PDF fill of many overlapping closed fragments.
    # Use the fragment centres in paint order, never join two distinct fills.
    parts = []
    last = None
    for item in path["items"]:
        if item[0] not in ("c","l"):
            raise ValueError("unsupported curve")
        if item[1] != last:
            parts.append([item[1]])
        parts[-1].extend(item[2:])
        last = item[-1]
    centers = []
    for part in parts:
        a = np.array(part)
        centers.append((a.min(0)+a.max(0))/2)
    return np.asarray(centers)


def raster(paths, width=2, size=64):
    a = np.concatenate(paths)
    span = np.ptp(a,axis=0)
    factor = (size-10)/max(float(span.max()),1e-5)
    origin = (a.max(0)+a.min(0))/2
    canvas = np.full((size*4,size*4),255,np.uint8)
    for path in paths:
        pts = np.rint(((path-origin)*factor+size/2)*4).astype(np.int32)
        cv.polylines(canvas,[pts],False,0,round(width*4),cv.LINE_AA)
        for pt in (pts[0],pts[-1]):
            cv.circle(canvas,pt,round(width*2),0,-1)
    return cv.resize(canvas,(size,size),interpolation=cv.INTER_AREA)


def fit(im):
    x,y,w,h = cv.boundingRect(255-im)
    scale = 54/max(w,h)
    crop = cv.resize(im[y:y+h,x:x+w],(round(w*scale),round(h*scale)),interpolation=cv.INTER_AREA)
    out = np.full((64,64),255,np.uint8)
    a,b = (64-crop.shape[0])//2,(64-crop.shape[1])//2
    out[a:a+crop.shape[0],b:b+crop.shape[1]] = crop
    return out


def coverage(a,b):
    x,y = a<160,b<160
    def hit(p,q):
        return float((p & (cv.dilate(q.astype('uint8'),np.ones((5,5),np.uint8))>0)).sum()/max(1,p.sum()))
    return min(hit(x,y),hit(y,x))


def prepare(writer, study):
    root,doc = source(writer)
    dest = folder(root.parent,"eval46")
    cfg = json.loads(read(dest/"selection.json",32768))
    if not re.fullmatch("[0-9a-f]{32}",study) or cfg["study"]!=study:
        raise ValueError("wrong source study")
    raw = read(checked(root/study)/"manifest.json",2000000)
    if sha(raw)!=cfg["study_sha256"]:
        raise ValueError("study changed")
    meta = json.loads(raw)
    if meta["writer_id"]!=writer or meta["pdf_sha256"]!=(root/"source.sha256").read_text():
        raise ValueError("writer mismatch")
    red = checked(root/"red")
    banned = set(json.loads(read(root/"exclude.json",200000)))
    rows = [r for r in meta["samples"] if r["crop_sha256"] not in banned|set(cfg["reject"])]
    for stem,c in cfg["extra"].items():
        if not re.fullmatch("[0-9]+-[0-9]+",stem):
            raise ValueError("invalid line")
        page = stem.split("-")[0]
        r, = [v for v in json.loads(read(red/(page+".json"),1000000)) if v["line"]==stem and v["char"]==c]
        rows.append(r)
    out = []
    sheet = Image.new("L",(1200,100*((len(rows)+7)//8)),255)
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("simhei.ttf",15)
    for r in rows:
        if not re.fullmatch("[0-9]+-[0-9]+",r["line"]):
            raise ValueError("invalid source")
        data = read(red/(r["line"]+".png"),1000000)
        if r.get("line_sha256",sha(data))!=sha(data):
            raise ValueError("changed pixels")
        im = cv.imdecode(np.frombuffer(data,np.uint8),0)
        x,y = r["offset"]
        w,h = r["box"][2:]
        crop = im[y:y+h,x:x+w]
        key = sha((255-crop).tobytes())
        if key!=r.get("crop_sha256",key) or key in banned:
            raise ValueError("invalid crop")
        sample = fit(crop)
        page = doc[r["page"]-1]
        drawings = {s["seqno"]:s for s in page.get_cdrawings()}
        paths = [path_centers(drawings[n]) for n in r["paths"]]
        trace = raster(paths)
        score = coverage(sample,trace)
        c = r["char"]
        role = "test" if c in cfg["test"] else "dev" if c in cfg["dev"] else "train"
        i = len(out)
        a,b = i%8*150,i//8*100
        for j,img in enumerate((sample,trace)):
            sheet.paste(Image.fromarray(img),(a+70*j,b))
        draw.text((a,b+66),f"{i}{c} {score:.2f}",font=font,fill=0)
        out.append(dict(char=c,page=r["page"],line=r["line"],box=r["box"],paths=r["paths"],
                        key=key,score=score,role=role,points=[p.tolist() for p in paths],
                        sample=sample.tolist()))
    sheet.save(dest/"traces.png")
    result = dict(writer=writer,pdf=meta["pdf_sha256"],rows=out)
    (dest/"samples.json").write_text(json.dumps(result,ensure_ascii=False),encoding="utf8")
    print(len(out),len({r["char"] for r in out}),sum(r["score"]>.83 for r in out))


if __name__=="__main__":
    import sys
    prepare(*sys.argv[1:])
