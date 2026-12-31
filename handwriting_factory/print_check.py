"""Reproducible no-template comparisons, kept separate from the training data."""
from pathlib import Path
from uuid import uuid4
import json
import re

import cv2 as cv
import numpy as np
from PIL import Image

from .clean_job import gray, latest, merged
from .cleanup import print_regions
from .factory import checked, folder, read, save
from .print_model import ChineseLines, guided_mask


def compare(page, lines, output):
    old = print_regions(page).astype(bool)
    new, boxes = guided_mask(page, lines)
    extra = new & ~old
    for name, mask in (("input", False), ("old",old), ("new",new), ("delta",~extra)):
        Image.fromarray(np.where(mask,255,page).astype(np.uint8)).save(output/(name+".png"))
    return old, new, dict(lines=len(lines), accepted=boxes,
                          extra_dark=int((extra & (page < 225)).sum()))


def score(old, new, visible, printed):
    return dict(visible=int(visible.sum()), printed=int(printed.sum()),
                old_print=int((printed & old).sum()), new_print=int((printed & new).sum()),
                old_loss=int((visible & old).sum()), new_loss=int((visible & new).sum()))


def writer_check(src, writer, engine):
    permission = json.loads(read(checked(src)/"authorization.json", 16384))
    if (permission.get("writer_id") != src.name or permission.get("separate") is not True
            or not permission.get("separation_reference")):
        raise ValueError("missing separation permission")
    base, rows = latest(checked(writer))
    if any(not re.fullmatch(r"d\d+-p\d+", r["key"]) for r in rows):
        raise ValueError("invalid job keys")
    twin = {tuple(r["template_for"]):r for r in rows if r["template_for"]}
    cache = folder(writer, "ocr32")
    output = folder(folder(writer, "print-check"), uuid4().hex)
    records = []

    def test(row, kind, page):
        key = row["key"]+"-"+kind
        dest = folder(output, key)
        lines = engine.detect(page, cache)
        old, new, stats = compare(page, lines, dest)
        record = dict(key=key, kind=kind, source=row["source"], page=row["page"],
                      pdf_sha256=row["pdf_sha256"], **stats)
        records.append(record)
        return old, new, record

    for row in rows:
        if row["group"] != "ink":
            continue
        page_dir = checked(base/row["key"])
        ref = twin.get((row["source"], row["page"]))
        if ref:
            # Neither the detector nor the filter receives reference layers.
            page = gray(page_dir/"source.png")
            old,new,record = test(row, "gray", page)
            blank = gray(checked(base/ref["key"])/"source.png")
            truth = gray(page_dir/"objects.png") < 225
            printed = (blank < 185) & ~truth
            record["score"] = score(old,new,truth & (page < 225),printed)
            # Synthetic black overlay is an additional stress test.
            black = np.where(truth,0,blank).astype(np.uint8)
            old,new,record = test(row, "black", black)
            record["score"] = score(old,new,truth & (blank >= 12),printed)
        test(row, "ink", gray(page_dir/"objects.png"))
    for group in ("bitmap","vector"):
        subset = [r for r in rows if r["group"] == group]
        if not subset:
            continue
        for index in sorted({0,len(subset)//2,len(subset)-1}):
            row = subset[index]
            test(row, "raw", gray(checked(base/row["key"])/"source.png"))
        if group == "bitmap":
            for row in subset:
                if row["page"] in (1,22,24,26):
                    layer = merged(checked(base/row["key"]))
                    test(row, "math", cv.cvtColor(layer,cv.COLOR_RGB2GRAY))
    result = dict(writer_id=src.name,job=output.name, parent=base.name,
                  model=engine.version, cases=len(records))
    save(output/"manifest.json",dict(**result,records=records))
    return result


def run(root: Path):
    output = checked(root/"PROCESSING")
    engine = ChineseLines()
    report = []
    for src in sorted(checked(root/"INPUT").iterdir()):
        try:
            if not re.fullmatch("[a-z0-9一-鿿][a-z0-9一-鿿_-]{0,63}",src.name):
                raise ValueError("invalid writer")
            report.append(writer_check(src,output/src.name,engine))
        except Exception as exc:
            report.append(dict(writer_id=src.name,error=str(exc)))
    return report
