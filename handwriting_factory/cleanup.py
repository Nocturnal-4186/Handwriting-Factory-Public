"""Reversible page-level masks for PDF layers rendered at 2000 px long edge."""
from dataclasses import dataclass

import cv2 as cv
import numpy as np


def paired_black(page, blank):
    """Same-size grayscale scans. Refuse mismatched templates rather than guess."""
    if page.shape != blank.shape or page.ndim != 2:
        raise ValueError("need equal sized grayscale pages")
    dark = blank < 190
    if dark.sum() < 100:
        raise ValueError("not enough printed pixels")
    (dx, dy), _ = cv.phaseCorrelate(np.float32(255-blank), np.float32(255-page))
    shifts = {(0, 0)}
    if abs(dx) <= 32 and abs(dy) <= 32:
        shifts.add((round(dx), round(dy)))
    def shifted(x, y):
        return cv.warpAffine(blank, np.float32([[1, 0, x], [0, 1, y]]),
                             page.shape[::-1], borderValue=255)
    def score(offset):
        ref = shifted(*offset)
        idx = ref < 190
        return float(np.mean(cv.absdiff(ref, page)[idx] < 16)) if idx.any() else 0
    offset = max(shifts, key=score)
    if score(offset) < 0.76:
        raise ValueError("template does not match")
    ref = shifted(*offset)
    # Ink lighter than the printed character can also be visible at an overlap.
    changed = cv.absdiff(ref, page) >= 12
    layer = np.where(changed, page, 255).astype(np.uint8)
    return layer, offset


@dataclass
class Mark:
    box: tuple
    shape: np.ndarray


def orange(rgb):
    return cv.inRange(cv.cvtColor(rgb, cv.COLOR_RGB2HSV), (10, 85, 205), (26, 255, 255))


def footer_marks(rgb):
    mask = orange(rgb)
    boxes = cv.connectedComponentsWithStats(cv.dilate(mask, np.ones((7, 24), np.uint8)))[2]
    marks = []
    for x, y, w, h, _ in boxes[1:].tolist():
        if x > rgb.shape[1]*0.4 or w < 100 or not 3.5 < w/h < 8:
            continue
        piece = mask[y:y+h, x:x+w]
        if cv.countNonZero(piece) < w*h*.09:
            continue
        a, b, c, d = cv.boundingRect(piece)
        signature = cv.resize(piece[b:b+d, a:a+c], (96, 16), interpolation=cv.INTER_AREA)
        marks.append(Mark((x,y,w,h), signature))
    return marks


def recurring(marks_by_page):
    # A mark must match at least two OTHER pages in the same source.
    result = {}
    for page, marks in marks_by_page.items():
        result[page] = []
        for mark in marks:
            hits = sum(any(cv.matchTemplate(mark.shape, other.shape, cv.TM_CCOEFF_NORMED)[0,0]
                           >= .62 for other in others)
                       for key, others in marks_by_page.items() if key != page)
            if hits >= 2:
                result[page].append(mark.box)
    return result


def graph_components(ink):
    # Short segments, equals signs and long horizontal fraction bars alone
    # do not qualify. Require a large connected shape and nonparallel edges.
    count, labels, boxes, _ = cv.connectedComponentsWithStats(ink)
    mask = np.zeros_like(ink)
    for label in range(1, count):
        x,y,w,h,area = boxes[label].tolist()
        if min(w,h) < 120 or max(w,h) < 160 or area > w*h*.17:
            continue
        part = np.uint8(labels[y:y+h, x:x+w] == label)
        # Radicals have a long cap at the top. Preserve the entire component.
        if part[:max(4, h//6)].sum(axis=1).max() >= .43*w:
            continue
        lines = cv.HoughLinesP(part, 1, np.pi/180, 50, minLineLength=80, maxLineGap=4)
        if lines is None:
            continue
        seg = lines.reshape(-1, 4).astype(float)
        angles = np.arctan2(seg[:,3]-seg[:,1], seg[:,2]-seg[:,0])
        # Do not classify a simple plus or multiplication sign as axes.
        yy, xx = np.nonzero(part)
        def outside(line):
            a,b,c,d = line
            return np.abs((d-b)*(xx-a)-(c-a)*(yy-b)) > 7*np.hypot(c-a,d-b)
        order = np.argsort(-np.hypot(seg[:,2]-seg[:,0], seg[:,3]-seg[:,1]))
        first = order[0]
        for second in order[1:]:
            if abs(np.sin(angles[second]-angles[first])) > .55:
                if np.mean(outside(seg[first]) & outside(seg[second])) > .12:
                    mask[y:y+h, x:x+w] |= part
                break
    return mask


def regular_print(black):
    """Flag straight, dense runs of uniformly sized dark glyphs for review."""
    mask = np.zeros_like(black)
    _, labels, boxes, _ = cv.connectedComponentsWithStats(black)
    ids = np.flatnonzero((boxes[:,2] >= 7) & (boxes[:,3] >= 14) &
                         (boxes[:,3] <= 65) & (boxes[:,2] <= 65) & (boxes[:,4] >= 45))
    if len(ids) < 6:
        return mask
    ids = ids[ids != 0]
    tops = boxes[ids,1]
    heights = boxes[ids,3]
    selected = set()
    for y,h in set(zip(tops.tolist(), heights.tolist())):
        row = ids[(abs(tops-y) <= 1) & (abs(heights-h) <= 2)]
        if len(row) < 6:
            continue
        row = row[np.argsort(boxes[row,0])]
        for run in np.split(row, np.flatnonzero(np.diff(boxes[row,0]) > h*3.5)+1):
            if len(run) >= (8 if h < 21 else 6) and np.ptp(boxes[run,0]) >= 3*h:
                selected.update(run.tolist())
    if selected:
        mask = np.uint8(np.isin(labels, list(selected)))
    return mask


def print_regions(gray):
    core = regular_print(np.uint8(gray < 185))
    if not core.any():
        return core
    dark = np.uint8(gray < 185)
    _, ids, stats, _ = cv.connectedComponentsWithStats(dark)
    boxes = cv.connectedComponentsWithStats(cv.dilate(core, np.ones((1, 76), np.uint8)))[2]
    selected = set()
    for x,y,w,h,_ in boxes[1:].tolist():
        if w < 5*h or w < 140:
            continue
        left, top, width, height, _ = stats.T
        hit = ((left >= x) & (left+width <= x+w) & (top >= y-2) & (top+height <= y+h+2) &
               (width <= 1.45*h) & (height <= h+4))
        selected.update(np.flatnonzero(hit).tolist())
    region = core | np.uint8(np.isin(ids, list(selected)))
    fringe = cv.dilate(region, np.ones((3,3), np.uint8))
    return region | (fringe & (1-dark))


def cleanup(rgb, boxes=(), bitmap=False, preserve_objects=False):
    """Return a cleaned layer plus a disjoint, lossless map of exclusions."""
    low = rgb.min(axis=2)
    active = low < 255
    reasons = np.zeros(low.shape, np.uint8)
    if preserve_objects:
        return rgb.copy(), reasons
    if boxes:
        hsv = cv.cvtColor(rgb, cv.COLOR_RGB2HSV)
        pigment = cv.inRange(hsv, (8, 30, 160), (29, 255, 255))
        for x,y,w,h in boxes:
            win = np.s_[y:y+h, x:x+w]
            reasons[win][pigment[win] > 0] = 1
    if bitmap:
        black = (rgb.max(axis=2)-low < 32) & (low < 185)
        printed = print_regions(np.where(black, low, 255).astype(np.uint8))
        reasons[(printed > 0) & (rgb.max(axis=2)-low < 32) & active] = 2
    # Only page-scale straight dividers. Keep crossing pixels near other strokes.
    ink = np.uint8(low < 220)
    for kernel in ((1, max(600, int(rgb.shape[1]*.55))), (max(520, int(rgb.shape[0]*.28)), 1)):
        line = cv.morphologyEx(ink, cv.MORPH_OPEN, np.ones(kernel, np.uint8),
                               borderType=cv.BORDER_CONSTANT, borderValue=0)
        if not line.any():
            continue
        band = cv.dilate(line, np.ones((5,5), np.uint8))
        nearby = cv.dilate(ink & (1-band), np.ones((13,13), np.uint8))
        # A long bar with ink above AND below may still be a fraction.
        if kernel[0] == 1:
            for y in np.flatnonzero(line.any(axis=1)):
                xs = np.flatnonzero(line[y])
                zone = slice(xs[0], xs[-1]+1)
                top = ink[max(0,y-65):max(0,y-8),zone].any(axis=0)
                bottom = ink[y+9:y+66,zone].any(axis=0)
                if (top & bottom).sum() > 0.14*len(xs):
                    band[max(0,y-4):y+5] = 0
        reasons[(band > 0) & (nearby == 0) & active] = 3
    graph = graph_components(ink & np.uint8(reasons == 0))
    # Include only anti-alias fringes immediately adjacent to detected shapes.
    edge = cv.dilate(graph, np.ones((3,3), np.uint8))
    reasons[((graph > 0) | ((edge > 0) & (low >= 220))) & active] = 4
    result = rgb.copy()
    result[reasons > 0] = 255
    return result, reasons
