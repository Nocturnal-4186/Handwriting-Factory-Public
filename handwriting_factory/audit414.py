"""Collect evidence from the actual source, without treating path fit as OCR."""
from collections import defaultdict
import re
import sys

import cv2 as cv
import numpy as np
import pymupdf

from .factory import checked, folder, save
from .screen45 import engine
from .sdt_samples import raster, sha
from .study411 import digest, load_json
from .study413 import context, source


def identity(row):
    return f"{row['page']}:" + ','.join(map(str, row['paths']))


def collect(writer, trial):
    dest, meta, base, previous, _, train, _, _ = context(writer, trial, archive=True)
    groups = {'train':train, 'dev':load_json(base,'dev.json')['rows']}
    if digest(groups['dev']) != previous['dev']:
        raise ValueError('development changed')
    for key, directory, spec in [('test412',base,previous), ('test413',dest,meta)]:
        report = load_json(directory,'results.json')
        pred = load_json(directory,'predictions.json')
        if (report['writer'] != writer or digest(report['refs']) != spec['blind']
                or report['predictions'] != digest(pred) or pred['writer'] != writer):
            raise ValueError('wrong source record')
        groups[key] = report['refs']
    result = {}
    for role, rows in groups.items():
        for r in rows:
            key = identity(r)
            if key in result:
                raise ValueError('duplicate source')
            result[key] = (role, r)
    return dest.parent.parent, result


def read_views(row, ocr):
    raw = np.asarray(row['sample'], np.uint8)
    trace = raster([np.asarray(p) for p in row['points']], 2.4)
    views = (raw, cv.erode(raw,np.ones((2,2),np.uint8)), trace)
    out = []
    for img in views:
        pred = ocr(255-img)
        out.append([''.join(c for c,_ in pred), min((v for _,v in pred), default=0.)])
    return out


def reasons(row, votes):
    """Only unanimous, individually strong readings may be screened further."""
    issues = []
    if not re.fullmatch('[一-鿿]',row['char']):
        issues.append('标签无效')
    if len(votes)!=3 or any(text != row['char'] for text,_ in votes):
        issues.append('单字识别不一致')
    if len(votes)!=3 or any(not .98 <= prob <= 1 for _,prob in votes):
        issues.append('识别分不足')
    if not .94 <= row['score'] <= 1:
        issues.append('切字边界待核')
    return issues


def evidence(page, paths, row, file):
    rects = np.array([paths[k]['rect'] for k in row['paths']])
    box = pymupdf.Rect(*rects[:,:2].min(0), *rects[:,2:].max(0))
    cx,cy = (box.x0+box.x1)/2, (box.y0+box.y1)/2
    h = max(17., box.height*1.05, box.width*.55)
    region = pymupdf.Rect(cx-h*4,cy-h,cx+h*4,cy+h)
    zoom = min(6., 980/region.width)
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom,zoom),clip=region)
    raw = pix.tobytes('png')
    if file.exists():
        if sha(checked(file).read_bytes())!=sha(raw):
            raise ValueError('conflicting source image')
    else:
        with file.open('xb') as stream:
            stream.write(raw)
    bounds = [(x*zoom-offset)/length*100 for x,offset,length in zip(
        box,(pix.x,pix.y,pix.x,pix.y),(pix.width,pix.height,pix.width,pix.height))]
    return dict(file=file.name, sha256=sha(raw), bounds=bounds)


def inspect_rows(writer, dest, rows):
    images = folder(dest,'context')
    ocr = engine()
    records = []
    by_page = defaultdict(list)
    for key,(role,r) in rows.items():
        by_page[r['page']].append((key,role,r))
    with source(writer)[1] as doc:
        for page_no in sorted(by_page):
            page = doc[page_no-1]
            paths = {p['seqno']:p for p in page.get_cdrawings()}
            for key,role,r in by_page[page_no]:
                name = digest(key)[:20]+'.png'
                view = evidence(page, paths, r, images/name)
                votes = read_views(r,ocr)
                records.append(dict(id=key, role=role, original=r['char'], page=page_no,
                    source=digest(r), view=view, votes=votes, path_fit=r['score'],
                    reasons=reasons(r,votes)))
    return records


def audit(writer, trial):
    parent, rows = collect(writer, trial)
    dest = folder(folder(parent,'eval414'),trial)
    records = inspect_rows(writer,dest,rows)
    save(dest/'audit.json', dict(writer=writer, trial=trial, records=records,
         pdf=checked(parent/'eval45'/'source.sha256').read_text()))
    for role in by_role(records):
        part = [r for r in records if r['role']==role]
        print(role,len(part),sum(not r['reasons'] for r in part),flush=True)


def by_role(records):
    return sorted({r['role'] for r in records})


if __name__ == '__main__':
    audit(*sys.argv[1:])
