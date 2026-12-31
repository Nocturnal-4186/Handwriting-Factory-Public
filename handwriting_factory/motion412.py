"""Movement evidence for reranking. A contact in a mask need not be one sweep."""
import cv2 as cv
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from .ink48 import dense
from .pen411 import compare, habit, learn, penalty, shape
from .sdt_samples import coverage, raster
from .sdt_trial import connected

# Character structure is declared independently of the generated trajectories.
import os
LEFT_RIGHT = frozenset(os.environ.get('HF_LEFT_RIGHT_CHARS', '林明休好江河'))


def sweep_profile(paths):
    """For both axes measure how far a single continuous stroke spans each cut.

    Also keep the 4x4 cells a path visits together. Coordinates come from the
    PDF fills or the generator, never from connected components of the mask.
    """
    ps = dense(paths)
    xy = np.vstack(ps)
    lo = xy.min(0)
    span = np.maximum(np.ptp(xy, axis=0), 1.)
    reach = np.zeros((2, 3))
    visits = np.zeros((16, 16))
    cuts = np.array([.35, .45, .55])
    for path in ps:
        norm = (path-lo)/span
        left = cuts - norm.min(0)[:, None]
        right = norm.max(0)[:, None] - cuts
        reach = np.maximum(reach, np.minimum(left, right))
        x, y = np.clip((norm*4).astype(int), 0, 3).T
        idx = np.unique(x+4*y)
        visits[np.ix_(idx, idx)] = 1.
    return np.r_[np.minimum(1., reach.ravel()/.3), visits[np.triu_indices(16, 1)]]


def crossing(profile):
    # At x=45%, a path must reach at least 18% of the width on both sides.
    return bool(profile[1] >= .6)


def profile_error(a, b):
    return [abs(a[:6]-b[:6]).mean(), abs(a[6:]-b[6:]).mean()]


def measurement(item, ref):
    return np.r_[compare(item, ref), profile_error(item['profile'], ref['profile'])]


def measured(v):
    ps = [np.asarray(p) for p in v['paths']]
    return dict(v, img=raster(ps, 2.4), habit=habit(ps), profile=sweep_profile(ps))


def score(items, refs):
    grouped = {}
    for r in refs:
        grouped.setdefault(r['char'], []).append(dict(r, profile=sweep_profile(r['points'])))
    if set(items) != set(grouped):
        raise ValueError('incomplete evaluation')
    return {c:np.mean([measurement(item, r) for r in grouped[c]], axis=0).tolist()
            for c, item in items.items()}


def structure(img):
    mask = img < 160
    x, y, w, h = cv.boundingRect(mask.astype(np.uint8))
    roi = mask[y:y+h, x:x+w]
    out = []
    for m in (roi, roi.T):
        projection = m.mean(axis=0)
        center = projection[len(projection)//3 : 2*len(projection)//3+1]
        out.extend([center.min(), center.mean(), projection.std()])
    return out


def span_model(train, table):
    groups = {}
    for r in train:
        groups.setdefault(r['char'], []).append(sweep_profile(r['points']))
    target = [np.mean(group, axis=0) for group in groups.values()]
    model = ExtraTreesRegressor(n_estimators=96, min_samples_leaf=3, random_state=412)
    return model.fit([shape(table[c])+structure(table[c]) for c in groups], target)


def unique(items):
    # Only retain legible alternatives if they exist. Duplicated greedy output
    # should not dominate either a character's training weight or its vote.
    good = [v for v in items if v['confidence'] >= .75]
    valid = good or [v for v in items if v['confidence'] > 0] or items
    found = {}
    for v in valid:
        key = tuple(tuple(map(tuple, p)) for p in v['paths'])
        found.setdefault(key, v)
    return list(found.values())


def feature_rows(c, items, target, scale, expected, template):
    rows = []
    for item in items:
        h, p, img = item['habit'], item['profile'], item['img']
        item['agreement'] = np.mean([coverage(img, t['img']) for t in items])
        dist = penalty(h, target, scale)
        spans = profile_error(p, expected)
        gap = abs(connected(img)-target[5]*scale[5])
        item['quality'] = (item['agreement'] + .35*item['confidence']
                           - .10*dist[0] - .04*dist[1] - .09*gap
                           - .08*spans[0] - .10*spans[1])
        rows.append([item['confidence'], item['agreement'], item['quality'],
                     item['family']=='adapted', item['family']=='old', item['bias'],
                     item['step']/100, gap, *dist, *spans, *h[:6], *p[:6],
                     p[6:].mean(), *structure(img), *structure(template),
                     *shape(template)[:3], float(c in LEFT_RIGHT)])
    x = np.asarray(rows, float)
    center = np.median(x, axis=0)
    return np.column_stack((x, x-center, abs(x-center)))


def features(pool, train, table):
    net, scale = learn(train, table)
    motion = span_model(train, table)
    targets = net.predict([shape(table[c]) for c in pool])
    profiles = motion.predict([shape(table[c])+structure(table[c]) for c in pool])
    groups = {}
    for c, target, expected in zip(pool, targets, profiles, strict=True):
        items = [measured(v) for v in unique(pool[c])]
        x = feature_rows(c, items, target, scale, expected, table[c])
        groups[c] = (items, x)
    return groups
