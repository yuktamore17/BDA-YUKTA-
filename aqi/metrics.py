import numpy as np


def scores(y, p):
    e = np.asarray(p, float) - np.asarray(y, float)
    y = np.asarray(y, float)
    return {"MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean()),
            "R2": 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()}


def block_bootstrap_diff(y, a, b, days, n=1000, seed=0):
    """MAE(a) - MAE(b) with a 95 % CI, resampling whole weeks.

    Hours and stations inside a week are strongly dependent, so an i.i.d. bootstrap
    would give intervals that are far too narrow.
    """
    d = np.abs(np.asarray(a, float) - y) - np.abs(np.asarray(b, float) - y)
    _, g = np.unique(np.asarray(days).astype("datetime64[W]"), return_inverse=True)
    s, c = np.bincount(g, d), np.bincount(g)
    pick = np.random.default_rng(seed).integers(0, len(s), (n, len(s)))
    boot = s[pick].sum(1) / c[pick].sum(1)
    return d.mean(), *np.percentile(boot, [2.5, 97.5])


def interval_scores(y, lo, hi, alpha):
    y = np.asarray(y, float)
    w = hi - lo
    winkler = w + 2 / alpha * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
    return {"coverage": ((y >= lo) & (y <= hi)).mean(), "width": w.mean(),
            "winkler": winkler.mean()}
