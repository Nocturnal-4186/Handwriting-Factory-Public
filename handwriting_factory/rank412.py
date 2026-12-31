"""Fit a candidate selector with equal weight per development character."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold

from .motion412 import measurement, sweep_profile

# The signs are fixed before fitting. The first target is the recognition
# filter, not an independent measure of character correctness.
WEIGHTS = np.array([1.5, 1., -.42, -.35, -.045, -.2, -.03, -.18, -.12, -.25, -.20])


def targets(groups, refs):
    grouped = {}
    for r in refs:
        grouped.setdefault(r['char'], []).append(dict(r, profile=sweep_profile(r['points'])))
    if set(grouped) != set(groups):
        raise ValueError('incomplete targets')
    return {c:np.array([np.mean([measurement(v, r) for r in grouped[c]], axis=0)
                       for v in items]) for c, (items, _) in groups.items()}


def fit_ranker(groups, labels, chars):
    x, y, weights = [], [], []
    for c in chars:
        features = groups[c][1]
        values = labels[c] @ WEIGHTS
        if len(values) <= 1:
            continue
        x.extend(features)
        y.extend(values - values.mean())
        weights.extend([1./len(values)]*len(values))
    model = ExtraTreesRegressor(n_estimators=128, min_samples_leaf=10,
                                max_features=.65, random_state=412, n_jobs=3)
    return model.fit(x, y, sample_weight=weights)


def decisions(groups, model):
    values = model.predict(np.vstack([x for _, x in groups.values()]))
    out = {}
    start = 0
    for c, (items, _) in groups.items():
        score = values[start:start+len(items)]
        start += len(items)
        quality = np.array([v['quality'] for v in items])
        # Deviation from group mean is used at training and inference.
        out[c] = {str(a):int(np.argmax(score+a*quality)) for a in (0., .25, .5, 1.)}
        out[c]['habit'] = int(quality.argmax())
    return out


def cross_validate(groups, labels):
    chars = np.array(sorted(groups))
    folds, choices = [], {}
    for train, test in KFold(5, shuffle=True, random_state=412).split(chars):
        model = fit_ranker(groups, labels, chars[train])
        validation = {str(c):groups[c] for c in chars[test]}
        choices.update(decisions(validation, model))
        folds.append(''.join(validation))
    trials = []
    for setting in next(iter(choices.values())):
        means = np.mean([labels[c][v[setting]] for c, v in choices.items()], axis=0)
        trials.append(dict(setting=setting, means=means.tolist(), score=float(means @ WEIGHTS)))
    return folds, choices, trials
