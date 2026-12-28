"""Confirmatory winter test of PROTOCOL.md: October 2025 to March 2026, never scored before.

    python scripts/23_winter_test.py --horizon 24
"""
import argparse
import importlib
import json
import time

import numpy as np
import pandas as pd

from aqi.config import SEED
from aqi.experts import WideDeep, fit_lgb
from aqi.recent import UPWIND, WEATHER, geometry, recent_masks
from aqi.severe import calibrate, event_scores, gfs_windows, murphy, region_shares, shift_base_rate, week_bootstrap
from aqi.splits import split_masks

DATES = dict(train_end=pd.Timestamp("2025-08-01"), test_start=pd.Timestamp("2025-10-01"), test_end=pd.Timestamp("2026-04-01"))
HYB, SEV, OLD, OLDP = "Current hybrid forecast", "+ weather forecasts", "Risk model 2015-18", "Point forecast 2015-18"
RADIUS_KM = 300
TRAIN_RATE = {24: (7598 / 280099, 712 / 280099), 72: (7270 / 266930, 716 / 266930)}        # share above 300 and 400 in training, printed by train()
classifier = importlib.import_module("19_severe").classifier
rolling = importlib.import_module("21_severe_followup").rolling
load = importlib.import_module("12_recent_forecast").load


def train(h, seeds):
    t0 = time.time()
    log = lambda *a: print(*a, f"{time.time() - t0:.0f}s", flush=True)
    f, X, y, now = load("data/era_recent.parquet", h)
    base = [c for c in X if c not in WEATHER + UPWIND]
    M = {k: np.flatnonzero(v & np.isfinite(y)) for k, v in recent_masks(f["Datetime"], h, **DATES).items()}
    meta = f[["StationId", "Datetime"]]
    tr, ga, ev = M["train"], M["gate"], np.r_[M["calib"], M["test"]]
    out = meta.iloc[ev].assign(part=np.repeat(["calib", "test"], [len(M["calib"]), len(M["test"])]), y=y[ev], aqi=now[ev])
    log(h, {k: (len(v), int((y[v] > 300).sum()), int((y[v] > 400).sum())) for k, v in M.items()})
    # models trained on 2015-2018, unchanged
    fo, Xo, yo, no = load("data/era_old.parquet", h)
    O = split_masks(fo["Datetime"], h)
    a, b = (np.flatnonzero(O[k] & np.isfinite(yo)) for k in ("train", "gate"))
    assert list(Xo) == base
    m = fit_lgb(Xo.iloc[a], (yo - no)[a], Xo.iloc[b], (yo - no)[b])
    out[f"{OLDP}|0"] = now[ev] + m.predict(X[base].iloc[ev])
    m = classifier(Xo.iloc[a], (yo > 300)[a].astype(float), Xo.iloc[b], (yo > 300)[b].astype(float), SEED)
    out[f"{OLD}|0"] = m.predict(X[base].iloc[ev], raw_score=True)
    del fo, Xo
    log("2015-18 models")
    st = json.load(open("data/recent_stations.json"))
    ids = np.sort(meta["StationId"].unique())
    near = geometry(*(np.array([st[str(i)][k] for i in ids]) for k in ("lat", "lon")))[0] < RADIUS_KM
    R = pd.concat([X[base], gfs_windows(meta, h), region_shares(meta, X["aqi"].to_numpy(), near)], axis=1)
    full = base + WEATHER + UPWIND
    ag, hr, d = f["Agency"].to_numpy(), (f["Datetime"] + pd.Timedelta(hours=h)).dt.hour.to_numpy(), y - now
    for s in range(seeds):
        for lim in (300, 400):
            e = (y > lim).astype(float)
            m = classifier(R.iloc[tr], e[tr], R.iloc[ga], e[ga], SEED + s)
            out[f"{SEV}|{s}" if lim == 300 else f"above 400|{s}"] = m.predict(R.iloc[ev], raw_score=True)
            log("classifier", lim, "seed", s, "rounds", m.best_iteration_)
        m = fit_lgb(X[full].iloc[tr], d[tr], X[full].iloc[ga], d[ga], random_state=SEED + s)
        g = np.maximum(0, now[ev] + m.predict(X[full].iloc[ev]))
        n = WideDeep(SEED + s).fit(X[full].iloc[tr], ag[tr], hr[tr], d[tr], X[full].iloc[ga], ag[ga], hr[ga], d[ga])
        w = np.maximum(0, now[ev] + n.predict(X[full].iloc[ev], ag[ev], hr[ev]))
        out[f"{HYB}|{s}"] = (g + w) / 2
        log("hybrid seed", s)
    out.to_parquet(f"data/winter_h{h}.parquet", index=False)


def old_on_2026(h):
    """The 2015-2018 models on July to December 2026. Not part of the plan; added after the winter result."""
    fo, Xo, yo, no = load("data/era_old.parquet", h)
    O = split_masks(fo["Datetime"], h)
    a, b = (np.flatnonzero(O[k] & np.isfinite(yo)) for k in ("train", "gate"))
    p = fit_lgb(Xo.iloc[a], (yo - no)[a], Xo.iloc[b], (yo - no)[b])
    m = classifier(Xo.iloc[a], (yo > 300)[a].astype(float), Xo.iloc[b], (yo > 300)[b].astype(float), SEED)
    f, X, y, now = load("data/era_recent.parquet", h)
    M = recent_masks(f["Datetime"], h)
    ev = np.flatnonzero((M["calib"] | M["test"]) & np.isfinite(y))
    out = f.iloc[ev][["StationId", "Datetime"]].copy()
    out[f"{OLDP}|0"], out[f"{OLD}|0"] = now[ev] + p.predict(X[list(Xo)].iloc[ev]), m.predict(X[list(Xo)].iloc[ev], raw_score=True)
    out.to_parquet(f"data/old_on_2026_h{h}.parquet", index=False)


def more_seeds(h, seeds=(1, 2)):
    """Two more seeds of the 2015-2018 models, for the winter test and (24 h) July to December 2026."""
    fo, Xo, yo, no = load("data/era_old.parquet", h)
    O = split_masks(fo["Datetime"], h)
    a, b = (np.flatnonzero(O[k] & np.isfinite(yo)) for k in ("train", "gate"))
    f, X, _, now = load("data/era_recent.parquet", h)
    X, key = X[list(Xo)], pd.MultiIndex.from_frame(f[["StationId", "Datetime"]])
    files = {k: pd.read_parquet(k) for k in (f"data/winter_h{h}.parquet", *(["data/old_on_2026_h24.parquet"] if h == 24 else []))}
    rows = {k: key.get_indexer(pd.MultiIndex.from_frame(d[["StationId", "Datetime"]])) for k, d in files.items()}
    assert all((i >= 0).all() for i in rows.values())
    for s in seeds:
        p = fit_lgb(Xo.iloc[a], (yo - no)[a], Xo.iloc[b], (yo - no)[b], random_state=SEED + s)
        m = classifier(Xo.iloc[a], (yo > 300)[a].astype(float), Xo.iloc[b], (yo > 300)[b].astype(float), SEED + s)
        for k, i in rows.items():
            files[k][f"{OLDP}|{s}"], files[k][f"{OLD}|{s}"] = now[i] + p.predict(X.iloc[i]), m.predict(X.iloc[i], raw_score=True)
        print(h, "seed", s, flush=True)
    for k, d in files.items():
        d.to_parquet(k, index=False)


def score(h):
    d = pd.read_parquet(f"data/winter_h{h}.parquet")
    part, t, y, now = d["part"].to_numpy(), d["Datetime"].to_numpy(), d["y"].to_numpy(float), d["aqi"].to_numpy(float)
    te = part == "test"
    own = lambda s, e: 1 / (1 + np.exp(-s[te]))
    fixed = lambda s, e: calibrate(s[~te], e[~te]).predict(s[te])
    rate = {300: TRAIN_RATE[h][0], 400: TRAIN_RATE[h][1]}
    moved = lambda s, e: shift_base_rate(np.clip(own(s, e), 1e-6, 1 - 1e-6), rate[lim], e[te].mean())     # uses the test rate, so only a diagnosis
    roll = lambda s, e: rolling(s, e, t, part, h)[te]
    jobs = [(300, HYB, "rolling map", roll, HYB), (300, SEV, "own probability", own, SEV), (300, HYB, "fixed map", fixed, HYB), (300, SEV, "fixed map", fixed, SEV),
            (300, SEV, "rolling map", roll, SEV), (300, SEV, "base rate corrected", moved, SEV), (300, OLDP, "rolling map", roll, OLDP), (300, OLD, "rolling map", roll, OLD), (300, OLD, "own probability", own, OLD),
            (400, HYB, "rolling map", roll, HYB), (400, SEV, "own probability", own, "above 400"), (400, SEV, "rolling map", roll, "above 400")]
    rows, sq = [], {}
    for lim, name, how, fn, col in jobs:
        e = (y > lim).astype(float)
        r, q = [], []
        low = now[te] <= lim
        ref = d[f"{HYB}|0"].to_numpy(float)[te][low]
        budget = int(e[te][low].sum())                          # as many alerts as there are events
        for c in [c for c in d if c.startswith(col + "|")]:
            s = d[c].to_numpy(float)
            p = fn(s, e)
            r.append({**event_scores(s[te], p, e[te], low, budget), **murphy(p, e[te])})
            q.append((p - e[te]) ** 2)
        assert len(ref) == low.sum()
        sq[lim, name, how] = np.mean(q, 0)
        rows.append({"horizon": h, "limit": lim, "model": name, "map": how, "seeds": len(q), **pd.DataFrame(r).mean().to_dict()})
    R = pd.DataFrame(rows).set_index(["limit", "model", "map"])
    for k in sq:
        base = (k[0], OLDP if k[1] in (OLD, OLDP) else HYB, "rolling map")
        R.loc[k, ["diff", "low95", "high95"]] = week_bootstrap(t[te], sq[k] - sq[base])
    # one more comparison in the table: every model against the recent-data hybrid
    for k in sq:
        if k[1] in (OLD, OLDP):
            R.loc[k, ["vs_hybrid", "vs_hybrid_low", "vs_hybrid_high"]] = week_bootstrap(t[te], sq[k] - sq[k[0], HYB, "rolling map"])
    if h == 24:
        wk = pd.Series(pd.DatetimeIndex(t[te]).to_period("W-SUN").start_time)
        e = y[te] > 300
        cols = {"observed": e.astype(float), "Hybrid, fixed map": fixed(d[f"{HYB}|0"].to_numpy(float), (y > 300).astype(float)), "Hybrid, weekly map": roll(d[f"{HYB}|0"].to_numpy(float), (y > 300).astype(float)),
                "Risk model 2025, own": own(d[f"{SEV}|0"].to_numpy(float), None), "Risk model 2015-18, own": own(d[f"{OLD}|0"].to_numpy(float), None)}
        pd.DataFrame(cols).groupby(wk.to_numpy()).mean().rename_axis("week").to_csv("results/winter_weekly.csv")
    for name in (HYB, OLDP):
        P = [d[c].to_numpy(float)[te] for c in d if c.startswith(name + "|")]
        k = (300, name, "rolling map")
        R.loc[k, "MAE"] = np.mean([np.abs(p - y[te]).mean() for p in P])
        R.loc[k, "MAE_persistence"] = np.abs(now - y)[te].mean()
        R.loc[k, "bias_above_300"] = np.mean([(p - y[te])[y[te] > 300].mean() for p in P])
        R.loc[k, "bias_above_400"] = np.mean([(p - y[te])[y[te] > 400].mean() for p in P])
    R.reset_index().to_csv(f"results/winter_h{h}.csv", index=False)
    print(R.round(4).T.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, required=True)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--old-on-2026", action="store_true")
    ap.add_argument("--more-seeds", action="store_true", help="add two seeds of the 2015-2018 models, then score")
    a = ap.parse_args()
    if a.old_on_2026:
        old_on_2026(a.horizon)
        raise SystemExit
    if a.more_seeds:
        more_seeds(a.horizon)
    elif not a.score_only:
        train(a.horizon, a.seeds)
    score(a.horizon)
