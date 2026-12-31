"""Fit local stroke width and test shorter SDT alternatives without adding strokes."""
from collections import Counter, defaultdict

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from .ink48 import dense, features, measure, paint
from .motion412 import measured, score
from .review411 import mask


def fit_pen(rows):
    # Integrate ink normal to each recorded path. Reject doubtful and crossing
    # pixels, and keep long traces or frequently seen characters from dominating.
    counts = Counter(r['char'] for r in rows)
    xs, ys, weights = [], [], []
    for row in rows:
        paths = dense(row['points'])
        image = np.asarray(row['sample'], np.uint8)
        mass = np.concatenate([measure(p, image) for p in paths])
        ok = (mass > .55) & (mass < 4.5)
        if not ok.any():
            continue
        center = np.median(mass[ok])
        xs.append(np.vstack([features(p) for p in paths])[ok])
        ys.append(np.clip(mass[ok], center*.5, center*1.35))
        weights.extend([1/(counts[row['char']]*ok.sum())]*ok.sum())
    model = ExtraTreesRegressor(n_estimators=48, min_samples_leaf=32, random_state=413)
    return model.fit(np.vstack(xs), np.concatenate(ys), sample_weight=weights)


def shorter(items, index, strength):
    # Compare with the frozen choice, never force a bridge across a pen lift.
    anchor = items[index]
    if not strength:
        return index
    length = anchor['habit'][2]
    def utility(i):
        v = items[i]
        saving = np.clip(1-v['habit'][2]/length, 0, .4)
        extra_lifts = abs(v['habit'][0]-anchor['habit'][0])
        return v['quality']-anchor['quality'] + strength*saving - .025*extra_lifts
    eligible = [i for i,v in enumerate(items)
                if .6*length <= v['habit'][2] < length
                and v['confidence'] >= max(.8, anchor['confidence']-.08)
                and v['agreement'] >= anchor['agreement']-.06]
    return max([index, *eligible], key=utility)


def reshape(item, scale, shear):
    paths = [np.asarray(p, float) for p in item['paths']]
    matrix = np.array([[scale, 0.], [shear, 1.]])
    return [p @ matrix for p in paths]


def nib(paths, pen):
    ps = dense(paths)
    widths = pen.predict(np.vstack([features(p) for p in ps]))
    segments = np.split(widths, np.cumsum(list(map(len, ps)))[:-1])
    out = []
    for p, segment in zip(ps, segments):
        local = np.convolve(np.pad(segment, 2, mode='edge'), [.1,.2,.4,.2,.1], 'valid')
        out.append(np.c_[p, local])
    return out


def render(strokes, gain):
    return paint([np.c_[s[:,:2], np.clip(s[:,2]*gain, .85, 3.1)] for s in strokes])


def recognition(ocr, image):
    return ''.join(t for t, _ in ocr(255-image))


def original(v, ocr):
    img = mask(v)
    return dict(v, ocr=recognition(ocr, img), img=img, fallback=False)


def apply(groups, picks, pen, ocr, setting, cache):
    strength, scale, shear, gain = setting
    out = {}
    for c, (items, _) in groups.items():
        idx = shorter(items, picks[c], strength)
        key = (c, idx, scale, shear)
        if key not in cache:
            paths = reshape(items[idx], scale, shear)
            cache[key] = (measured(dict(items[idx], paths=[p.tolist() for p in paths])),
                          nib(paths, pen) if gain else None)
        v, strokes = cache[key]
        img = render(strokes, gain) if gain else v['img']
        text = recognition(ocr, img)
        if text != c:
            out[c] = dict(original(items[picks[c]], ocr), fallback=True)
        else:
            out[c] = dict(v, img=img, ocr=text, fallback=False)
    return out


def ink(img):
    return float((255.-img).sum()/255.)


def aspect(paths):
    dx, dy = np.ptp(np.vstack(paths), axis=0)
    return float(np.log(max(dx, 1e-6)/max(dy, 1e-6)))


def evaluate(items, refs):
    scores = score(items, refs)
    extras = defaultdict(list)
    for r in refs:
        c = r['char']
        v = items[c]
        sample = np.asarray(r['sample'], np.uint8)
        extras[c].append([abs(ink(v['img'])-ink(sample)),
                          abs(aspect(v['paths'])-aspect(r['points'])),
                          ink(v['img']), ink(sample)])
    for c in scores:
        scores[c].extend(np.mean(extras[c], axis=0).tolist())
    return scores
