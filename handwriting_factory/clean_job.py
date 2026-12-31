"""Stage 3.2. Read isolated stage 3.1 jobs, never edit source material."""
import json
import re
from pathlib import Path
from uuid import uuid4

import cv2 as cv
import numpy as np
from PIL import Image

from .cleanup import cleanup, footer_marks, paired_black, recurring, print_regions
from .factory import checked, folder, read, save


def image(path):
    with Image.open(checked(path)) as im:
        return np.array(im.convert("RGB"))


def merged(path):
    layers = [image(path / f) for f in ("objects.png", "candidate.png", "neutral.png")
              if (path / f).exists()]
    return np.minimum.reduce(layers) if layers else None


def gray(path):
    return cv.cvtColor(image(path), cv.COLOR_RGB2GRAY)


def evaluate_pair(note, template, dest):
    # The reference layer is used only for evaluation, never by the two filters.
    page, blank = gray(note / "source.png"), gray(template / "source.png")
    layer, shift = paired_black(page, blank)
    marked = print_regions(page).astype(bool)
    loose = page.copy()
    loose[marked] = 255
    truth = gray(note / "objects.png") < 225
    printed = (blank < 185) & ~truth
    visible = (page < 225) & truth
    for name, data in (("gray",page), ("unpaired",loose), ("paired",layer)):
        Image.fromarray(data).save(dest / (name+".png"))
    def metric(result):
        return dict(print_removed=int((printed & (result >= 185)).sum()),
                    ink_kept=int((visible & (result < 225)).sum()))
    black = np.where(truth, 0, blank).astype(np.uint8)
    black_result, _ = paired_black(black, blank)
    black_mask = print_regions(black).astype(bool)
    black_visible = truth & (blank >= 12)
    stress = dict(visible=int(black_visible.sum()), hidden=int((truth & ~black_visible).sum()),
                  paired_kept=int((black_visible & (black_result == 0)).sum()),
                  unpaired_kept=int((black_visible & ~black_mask).sum()),
                  unpaired_removed=int((printed & black_mask).sum()),
                  paired_removed=int((printed & (black_result >= 185)).sum()))
    return dict(shift=shift, black_stress=stress, print_pixels=int(printed.sum()), ink_pixels=int(visible.sum()),
                unpaired=metric(loose), paired=metric(layer))


def latest(writer):
    jobs = checked(writer / "separation")
    for item in sorted(jobs.iterdir(), key=lambda p: p.stat().st_mtime_ns, reverse=True):
        if not re.fullmatch("[a-f0-9]{32}", item.name):
            continue
        manifest = checked(item) / "manifest.json"
        if not manifest.is_file():
            continue
        doc = json.loads(read(manifest, 8_000_000))
        if (doc.get("method") == "pdf-layers-v2" and doc["writer_id"] == writer.name
                and doc["job"] == item.name and not doc["failed"] and doc["records"]):
            return item, doc["records"]
    raise ValueError("run separate first")


def clean_writer(writer, source):
    auth = json.loads(read(checked(source) / "authorization.json", 16384))
    if (auth.get("writer_id") != writer.name or auth.get("separate") is not True
            or not str(auth.get("separation_reference") or "").strip()):
        raise ValueError("missing separation permission")
    base, records = latest(checked(writer))
    dest = folder(folder(writer, "cleanup"), uuid4().hex)
    marks, template = {}, {}
    for row in records:
        key = row["key"]
        if not re.fullmatch(r"d\d+-p\d+", key):
            raise ValueError("invalid page key")
        page = checked(base / key)
        if row["template_for"]:
            template[tuple(row["template_for"])] = page
        if row["group"] == "bitmap":
            marks.setdefault(row["pdf_sha256"], {})[key] = footer_marks(image(page / "candidate.png"))
    boxes = {k: v for group in marks.values() for k,v in recurring(group).items()}
    results = []
    for row in records:
        key = row["key"]
        page = base / key
        info = {k: row[k] for k in ("key","source","page","pdf_sha256","group")}
        results.append(info)
        before = merged(page)
        if before is None:
            continue
        out = folder(dest, key)
        # Isolated Ink annotations can be handwritten equations touching axes.
        # Keep native annotations and quarantine pure gray/graph pages.
        review = row["group"] in ("neutral","sparse")
        after, mask = cleanup(before, boxes.get(key, []), bitmap=row["group"] == "bitmap",
                              preserve_objects=bool(row["ink_objects"]) or review)
        if row["group"] == "neutral":
            # Keep gray-only pages in review, but still test regular print.
            flags = (print_regions(cv.cvtColor(before, cv.COLOR_RGB2GRAY)) > 0) & (before.min(2) < 255)
            after[flags] = 255
            mask[flags] = 2
        removed = np.where(mask[:,:,None]>0, before, np.uint8(255))
        if not np.array_equal(np.minimum(after, removed), before):
            raise ValueError("layer reconstruction failed")
        for name, data in (("before",before), ("clean",after), ("removed",removed), ("mask",mask)):
            Image.fromarray(data).save(out / (name+".png"))
        info.update(footer_boxes=boxes.get(key, []), review_only=review,
                    excluded=np.bincount(mask.ravel(), minlength=5)[1:].tolist())
        twin = template.get((row["source"],row["page"]))
        if twin and row["ink_objects"]:
            try:
                info["pair"] = evaluate_pair(page, twin, out)
                info["template_key"] = twin.name
            except ValueError as exc:
                info["pair_error"] = str(exc)
    summary = dict(writer_id=writer.name, job=dest.name, parent=base.name,
                   method="cleanup-v2", pages=len(results))
    save(dest / "manifest.json", dict(**summary, records=results))
    return summary


def run(root: Path):
    output = checked(root / "PROCESSING")
    results = []
    for src in sorted(checked(root / "INPUT").iterdir()):
        try:
            if not re.fullmatch("[a-z0-9一-鿿][a-z0-9一-鿿_-]{0,63}", src.name):
                raise ValueError("invalid writer ID")
            results.append(clean_writer(output / src.name, src))
        except Exception as exc:
            results.append(dict(writer_id=src.name, error=str(exc)))
    return results
