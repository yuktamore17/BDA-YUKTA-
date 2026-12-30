"""Season-anchored prior correction: repair a model that has not seen the coming season, without retraining it.

A classifier trained on a few months carries the event rate of those months. Bayes' rule says how its odds change when
the rate changes and the inputs of events and non-events do not:

    logit p' = logit p + s * (1 - c) * max(0, logit r_season - logit r_train)

r_train is the event rate of a region in the training window. r_season is the rate in the same region around the same date one
year earlier, so it is known long before the forecast and needs only counts, not old sensor data. c is the share of the season
around the date that the training window covers in any year: a model trained on whole years is left alone. The full shift (s = 1)
counts the season twice, because recent readings already carry part of it, so s is smaller and fixed in advance.
"""
import numpy as np
import pandas as pd

DAY = np.timedelta64(1, "D")


def logit(p):
    return np.log(p) - np.log1p(-p)


class Anchor:
    """Daily event counts per group, with rates over any window. A group's rate is shrunk to the rate of all groups."""

    def __init__(self, time, group, event, prior=500):
        ok = np.isfinite(event)
        d = np.asarray(time)[ok].astype("datetime64[D]")
        self.first, self.prior = d.min(), prior
        self.groups = pd.Index(np.unique(np.asarray(group)[ok]))
        shape = (int((d.max() - self.first) / DAY) + 2, len(self.groups))
        k = ((d - self.first) / DAY).astype(int) * shape[1] + self.groups.get_indexer(np.asarray(group)[ok])
        size = shape[0] * shape[1]
        full = lambda v: np.vstack([np.zeros(shape[1]), np.bincount(k, v, size).reshape(shape).cumsum(0)])
        self.n, self.hit = full(np.ones(ok.sum())), full(np.asarray(event)[ok].astype(float))

    def overall(self, start, end):
        """Rate of all groups together over one window."""
        a, b = (int(np.clip((np.datetime64(x, "D") - self.first) / DAY, 0, len(self.n) - 1)) for x in (start, end))
        return float((self.hit[b] - self.hit[a]).sum() / (self.n[b] - self.n[a]).sum())

    def rate(self, start, end):
        """Rate per group over [start, end), given as days; one row per window."""
        a, b = (np.clip(((np.atleast_1d(np.asarray(x, "datetime64[D]")) - self.first) / DAY).astype(int), 0, len(self.n) - 1) for x in (start, end))
        n, hit = self.n[b] - self.n[a], self.hit[b] - self.hit[a]
        total = (hit.sum(1, keepdims=True) + 1) / (n.sum(1, keepdims=True) + 1000)          # never exactly 0
        return (hit + self.prior * total) / (n + self.prior)


def coverage(days, train, half=15):
    """Share of the dates within `half` days of each day of the year that fall in the training window [start, end)."""
    seen = np.zeros(366, bool)
    span = np.arange(np.datetime64(train[0], "D"), np.datetime64(train[1], "D"))
    seen[pd.DatetimeIndex(span).day_of_year - 1] = True
    around = (pd.DatetimeIndex(days).day_of_year.to_numpy()[:, None] - 1 + np.arange(-half, half + 1)) % 365
    return seen[around].mean(1)


def anchored(z, time, group, anchor, train, strength=1., half=15, lag=364, gate=True, up=True):
    """Corrected log-odds. train: (start, end) of the training window. No outcome after time - lag + half days is used."""
    if lag <= half + 2:
        raise ValueError("the season window reaches the forecast time")
    days, i = np.unique(np.asarray(time).astype("datetime64[D]"), return_inverse=True)
    shift = logit(anchor.rate(days - (lag + half) * DAY, days - (lag - half - 1) * DAY)) - logit(anchor.rate(*train))[0]
    if up:
        shift = np.maximum(shift, 0)
    if gate:
        shift = shift * (1 - coverage(days, train, half))[:, None]
    j = anchor.groups.get_indexer(np.asarray(group))
    return np.asarray(z, float) + strength * np.where(j < 0, 0, shift[i, np.maximum(j, 0)])


def label_shift(z, time, rate, days=28, rounds=100):
    """Published alternative (Saerens et al., 2002): estimate the new rate by expectation-maximisation on recent forecasts alone.

    For each day it uses the forecasts issued in the `days` before it."""
    day = np.asarray(time).astype("datetime64[D]")
    out = np.array(z, float)
    grid = np.clip(np.round(np.asarray(z, float), 1), -14, 14)
    levels, k = np.unique(grid, return_inverse=True)
    u, i = np.unique(day, return_inverse=True)
    C = np.bincount(i * len(levels) + k, minlength=len(u) * len(levels)).reshape(len(u), -1)
    q = 1 / (1 + np.exp(-levels))
    for a, d in enumerate(u):
        c = C[(u < d) & (u >= d - days * DAY)].sum(0)
        if c.sum() == 0:
            continue
        new = rate
        for _ in range(rounds):
            w = q * new / rate / (q * new / rate + (1 - q) * (1 - new) / (1 - rate))
            new = np.clip((w * c).sum() / c.sum(), 1e-5, 1 - 1e-5)
        out[i == a] += logit(new) - logit(rate)
    return out
