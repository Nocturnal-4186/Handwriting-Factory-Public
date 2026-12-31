"""PP-OCRv4 guided cleanup. Input is one flattened grayscale image."""
import hashlib
import json
import re
from functools import cached_property

import cv2 as cv
import numpy as np

from .cleanup import print_regions
from .factory import checked, read, save


class ChineseLines:
    version = "rapidocr-1.4.4-ppocrv4-cpu-v1"

    @cached_property
    def engine(self):
        from rapidocr_onnxruntime import RapidOCR
        return RapidOCR(intra_op_num_threads=4, inter_op_num_threads=1, use_cls=False)

    def detect(self, page, cache):
        if page.ndim != 2 or page.dtype != np.uint8:
            raise ValueError("expected 8-bit grayscale")
        signature = hashlib.sha256(str(page.shape).encode() + page.tobytes()).hexdigest()
        file = checked(cache) / f"{self.version}-{signature}.json"
        if file.exists():
            return json.loads(read(file, 8_000_000))["lines"]
        results, _ = self.engine(page, use_cls=False)
        lines = [dict(box=np.int32(box).tolist(), text=text, confidence=float(score))
                 for box, text, score in results or []]
        save(file, dict(lines=lines, input_sha256=signature, model=self.version))
        return lines


def guided_mask(page, lines):
    """Use Chinese text lines as proposals, never as rectangular erasers."""
    dark = np.uint8(page < 185)
    _, labels, stats, _ = cv.connectedComponentsWithStats(dark)
    x, y, w, h, area = stats.T
    mids = y + h / 2
    selected = set()
    accepted = []
    for line in lines:
        box = np.asarray(line["box"])
        left, top = box.min(axis=0)
        right, bottom = box.max(axis=0)
        chinese = len(re.findall("[一-鿿]", line["text"]))
        if chinese < 3 or line["confidence"] < (.85 if chinese >= 7 else .89) or right-left < 2.5*(bottom-top):
            continue
        if abs(box[0,1]-box[1,1]) > .045*(right-left):
            continue
        inside = (x >= left-4) & (x+w <= right+4)
        center = (top+bottom)/2
        seeds = np.flatnonzero(inside & (abs(mids-center) <= (bottom-top)*.2) &
                               (h >= max(14, (bottom-top)*.45)) & (h <= bottom-top+3) &
                               (w <= h*1.6) & (area >= 35))
        if len(seeds) < 3:
            continue
        # Establish a local type baseline using both top and bottom alignment.
        votes = (abs(y[seeds,None]-y[seeds]) <= 2) & (abs(h[seeds,None]-h[seeds]) <= 2)
        best = votes[np.argmax(votes.sum(axis=1))]
        aligned = seeds[best]
        if len(aligned) < 3 or np.ptp(x[aligned]) < 1.3*np.median(h[aligned]):
            continue
        start = np.median(y[aligned])
        height = np.median(h[aligned])
        if height > 45 or (len(aligned) < 5 and line["confidence"] < .89):
            continue
        safe = inside & (y >= start-2) & (y+h <= start+height+2) & (w < 1.6*height)
        # Tiny detached marks and long narrow strokes might be operators.
        safe &= (h >= .4*height) & (w <= 4*h)
        safe &= (x >= x[aligned].min()-height*3) & (x <= x[aligned].max()+height*3)
        selected.update(np.flatnonzero(safe).tolist())
        accepted.append(line["box"])
    base = print_regions(page).astype(bool)
    if not selected:
        return base, accepted
    core = np.uint8(np.isin(labels, list(selected)))
    fringe = cv.dilate(core, np.ones((3,3),np.uint8)) & (1-dark)
    return base | ((core | fringe) > 0), accepted
