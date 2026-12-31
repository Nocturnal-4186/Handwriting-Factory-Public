"""Propose review-only character crops on the original clean RGB pixel grid."""
from math import isfinite
import unicodedata

import cv2 as cv
import numpy as np


def _category(char):
    name = unicodedata.name(char, "")
    if name.startswith(("CJK UNIFIED IDEOGRAPH", "CJK COMPATIBILITY IDEOGRAPH")):
        return "han"
    if char.isdigit():
        return "digit"
    if "LATIN" in name and char.isalpha():
        return "latin"
    if unicodedata.category(char) == "Sm" or char in "-−*/^%÷×∫√π∞":
        return "math"
    if unicodedata.category(char).startswith("P"):
        return "punctuation"
    return "other"


def _weight(char):
    if unicodedata.east_asian_width(char) in ("W", "F"):
        return 1.
    if char in "ilI.,:!|'":
        return .38
    if char in "WMwm":
        return .95
    return .7


def _cuts(ink, chars):
    """Prefer gaps near expected boundaries, penalizing severed strokes."""
    width = ink.shape[1]
    projection = ink.sum(axis=0)
    weights = np.array([_weight(c) for c in chars])
    sizes = weights * width / weights.sum()
    cuts = [0]
    for i, mid in enumerate(np.cumsum(sizes)[:-1]):
        # Leave at least one column for each remaining character, even if
        # the recognition is implausibly long for a very narrow box.
        last = width - len(chars) + i + 1
        lo = min(last, max(cuts[-1]+1, int(mid - .48*sizes[i])))
        hi = min(last, int(np.ceil(mid + .48*sizes[i+1])))
        candidates = np.arange(lo, max(lo, hi)+1)
        # A cut at x leaves column x on the right side of the boundary.
        a, b = projection[candidates-1], projection[candidates]
        distance = np.abs(candidates - mid) / max(1., (sizes[i]+sizes[i+1])/2)
        cost = distance + .7*((a+b)>0) + 3*np.minimum(a,b)/ink.shape[0]
        cuts.append(int(candidates[cost.argmin()]))
    cuts.append(width)
    return cuts


def split(page, lines):
    """Return half-open boxes. Confidence is for the OCR line, never the cut."""
    if page.ndim != 3 or page.shape[2] != 3 or page.dtype != np.uint8:
        raise ValueError("expected an 8-bit RGB page")
    height, width = page.shape[:2]
    proposals = []
    for index, line in enumerate(lines):
        chars = [c for c in line["text"] if c.isprintable() and not c.isspace()]
        if not chars:
            continue
        score = float(line["confidence"])
        quad = np.asarray(line["box"], dtype=float)
        if (not isfinite(score) or not 0 <= score <= 1 or quad.shape != (4, 2)
                or not np.isfinite(quad).all()):
            raise ValueError("invalid OCR detection")
        x, y = np.maximum(0, np.floor(quad.min(axis=0))).astype(int).tolist()
        r, b = np.minimum([width, height], np.ceil(quad.max(axis=0))).astype(int).tolist()
        if r <= x or b <= y:
            continue
        flags = []
        if score < .85:
            flags.append("low_confidence")
        if len(chars) > 1:
            flags.append("estimated_split")
        if any(_category(c) == "math" for c in chars):
            flags.append("possible_formula")
        vertical = len(chars) > 1 and b-y > 1.5*(r-x)
        if vertical:
            flags.append("vertical_order")
        elif abs(quad[0,1]-quad[1,1]) > .2*(b-y):
            flags.append("tilted")

        # Detect light, colored ink without changing the original crop. Allow
        # a small margin for strokes extending beyond a tight detector box.
        margin = max(1, round(.08*min(b-y, r-x)))
        left, top = max(0, x-margin), max(0, y-margin)
        roi = page[top:b+margin, left:r+margin]
        mask = np.uint8(roi.min(axis=2) < 245)
        if not mask[y-top:b-top, x-left:r-left].any():
            continue
        _, labels, stats, _ = cv.connectedComponentsWithStats(mask)
        # Ignore isolated specks and neighbors lying entirely in the margin.
        keep = np.zeros(len(stats), bool)
        keep[np.unique(labels[y-top:b-top, x-left:r-left])] = True
        keep[0] = False
        ink = (keep & (stats[:, cv.CC_STAT_AREA] >= 2))[labels]
        if vertical:
            ink = ink.T
        active = np.flatnonzero(ink.any(axis=0))
        if not active.size or active[-1]-active[0]+1 < len(chars):
            continue
        start = int(active[0])
        ink = ink[:, start:active[-1]+1]
        cuts = _cuts(ink, chars)
        for char, lo, hi in zip(chars, cuts, cuts[1:]):
            rows, cols = np.nonzero(ink[:, lo:hi])
            if len(rows) < 2:
                continue
            u, v = start + lo + int(cols.min()), int(rows.min())
            s, t = start + lo + int(cols.max())+1, int(rows.max())+1
            if vertical:
                u, v, s, t = v, u, t, s
            risks = flags.copy()
            if any(0 < k < ink.shape[1] and ink[:, k-1].any() and ink[:, k].any()
                   for k in (lo, hi)):
                risks.append("touching")
            if len(rows) < 10 or max(s-u, t-v) < 8:
                risks.append("tiny")
            if u == 0 or v == 0 or s == roi.shape[1] or t == roi.shape[0]:
                risks.append("edge")
            proposals.append(dict(character=char, box=[left+u, top+v, left+s, top+t],
                                  confidence=score, category=_category(char),
                                  flags=risks, line_index=index))
    return proposals
