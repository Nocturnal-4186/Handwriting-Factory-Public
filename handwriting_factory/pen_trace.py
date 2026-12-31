"""Trace pen fragments through captured ink and compose them in a 96-unit frame."""
from heapq import heappop, heappush
from statistics import median

import cv2
import numpy as np
from PIL import Image, ImageDraw


def segment(radius, start, end):
    # Prefer the medial axis, including at variable-width bends. Never cross white.
    queue = [(0, start)]
    costs, parent = {start: 0}, {}
    while queue:
        cost, p = heappop(queue)
        if cost != costs[p]:
            continue
        if p == end:
            path = [p]
            while p != start:
                p = parent[p]
                path.append(p)
            return path[::-1]
        x, y = p
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                q = x+dx, y+dy
                if not (0 <= q[0] < 96 and 0 <= q[1] < 96):
                    continue
                r = float(radius[q[1], q[0]])
                if r:
                    value = cost + (1.414 if dx and dy else 1) * (.12 + 1/r**2)
                    if value < costs.get(q, float('inf')):
                        costs[q], parent[q] = value, p
                        heappush(queue, (value, q))
    raise ValueError(f"disconnected ink between {start} and {end}")


def trace(mask, guides):
    points = np.asarray(guides, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 2 or not 2 <= len(points) <= 32
            or not np.isfinite(points).all() or points.min() < 0 or points.max() > 95):
        raise ValueError("expected 2-32 guide points inside the 96-unit frame")
    if mask.size != (96, 96) or mask.mode != "L" or not mask.getbbox():
        raise ValueError("expected a normalized training mask")
    dist = cv2.distanceTransform(np.asarray(mask), cv2.DIST_L2, 5)
    ink = np.argwhere(dist > 0)[:, ::-1]
    anchors = []
    for point in points:
        distances = np.linalg.norm(ink-point, axis=1)
        if distances.min() > 4:
            raise ValueError(f"no ink near {point}")
        idx = np.argmin(distances - .6*np.minimum(4, dist[ink[:, 1], ink[:, 0]]))
        anchors.append(tuple(map(int, ink[idx])))
    path = [anchors[0]]
    for start, end in zip(anchors, anchors[1:]):
        path.extend(segment(dist, start, end)[1:])
    if len(path) < 4:
        raise ValueError("short trace")
    samples = np.array([(x, y, dist[y, x]) for x, y in path], dtype=float)
    return cv2.GaussianBlur(samples, (1, 7), 1.2, borderType=cv2.BORDER_REPLICATE)


def compose(training, parts, layout):
    """Parts map names to (donor character, guides). Layout controls placement only."""
    if not 1 <= len(layout) <= 64:
        raise ValueError("expected 1-64 fragments")
    strokes = []
    for name, box in layout:
        donor, guides = parts[name]
        if donor not in training:
            raise ValueError("unknown training donor: " + donor)
        try:
            path = trace(training[donor], guides)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
        xy = path[:, :2]
        span = np.ptp(xy, axis=0)
        # Fit the fragment to its box without stretching the pen tip.
        origin, stop = np.asarray(box, float).reshape(2, 2)
        xy[:] = origin + (xy - xy.min(axis=0)) / np.maximum(span, 1) * (stop-origin)
        if not np.isfinite(xy).all() or xy.min() < 5 or xy.max() > 90:
            raise ValueError("invalid placement")
        strokes.append(path)
    typical = median(float(np.median(s[:, 2])) for s in strokes)
    scale = 6
    canvas = Image.new("L", (96*scale, 96*scale))
    brush = ImageDraw.Draw(canvas)
    for path in strokes:
        for a, b in zip(path, path[1:]):
            count = max(1, int(np.linalg.norm(a[:2]-b[:2])*3))
            for x, y, radius in np.linspace(a, b, count+1):
                # Cap distance-transform spikes where two unrelated strokes cross.
                r = max(.65, min(radius, typical*1.35)-.28)*scale
                x, y = x*scale, y*scale
                brush.ellipse((x-r, y-r, x+r, y+r), fill=255)
    return canvas.resize((96, 96), Image.Resampling.LANCZOS).point(lambda v: 255 if v >= 128 else 0)


def comparison(stage):
    import json
    from html import escape
    doc = json.loads((stage / "manifest.json").read_bytes())
    recipe = doc["recipe"]
    page = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width">
<title>实采笔画重组 · 开发对照</title>
<style>body{font:16px/1.6 system-ui;color:#183549;background:#f4f6f7;max-width:960px;margin:auto;padding:1em}
section{background:white;padding:1em;margin:1em 0;border-radius:16px;break-inside:avoid}
div{display:grid;grid-template-columns:repeat(4,1fr);text-align:center}
img{width:100%;max-width:190px;display:block;margin:auto}b,a,h2{color:#006965}
small{display:block;color:#456}h2{margin:0}p{margin:.5em 0}
@media(max-width:600px){div{grid-template-columns:1fr 1fr}}</style>
<h1>实采笔画重组 · 开发对照</h1>
<p>新版从同一个人的其他字提取笔画，按手工指定的结构重组。楷体和旧版只供比较。已看过对照字，不作为盲测。</p>
<p>下方标出墨迹像素数和与实采的平均 Dice。多涂墨也可能提高重合度，请观察笔势、粘连和留白。</p>"""
    for check in doc["validation"]:
        c = check["character"]
        prefix = f"{ord(c):04X}"
        page += f'<section><h2>{escape(c)}</h2><div>'
        images = [("楷体", prefix+"-base.png", check["before"]),
                  ("旧版", prefix+"-old.png", check["baseline"]),
                  ("笔画重组", prefix+".png", check["after"])]
        images.extend(("实采", row["image"], None) for row in check["captures"])
        for label, filename, score in images:
            with Image.open(stage / filename) as img:
                area = img.histogram()[0]
            metric = "" if score is None else f" · Dice {score:.3f}"
            page += f'<span><b>{label}</b><img src="{filename}"><small>{area} 像素{metric}</small></span>'
        sources = [f"{name} ← {recipe['parts'][name][0]}" for name, _ in recipe["layout"][c]]
        page += '</div><p>笔迹来源　' + escape("　".join(sources)) + '</p></section>'
    page += '<a href="evaluation.html">逐字评估新版与楷体</a>　<a href="manifest.json">核对样本编号与布局</a>'
    (stage / "compare.html").write_text(page, encoding="utf8")
