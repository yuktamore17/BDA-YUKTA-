"""Independent holdout of PROTOCOL.md: eighteen quarters, July 2020 to December 2024.

    python scripts/31_holdout.py --part 0 --parts 2      # train and predict half of the quarters
    python scripts/31_holdout.py --score
"""
import argparse
import importlib
import time

import numpy as np
import pandas as pd

from aqi.config import SEED
from aqi.experts import fit_lgb
from aqi.features import add_calendar
from aqi.severe import murphy, week_bootstrap
from aqi.splits import split_masks

H, SIZE, SIZE_ALL = 24, 250_000, 500_000
QUARTERS = pd.period_range("2020Q3", "2024Q4", freq="Q")
KEEP = ["StationId", "Datetime", "first", "y", "y_pub", "pub"]
classifier = importlib.import_module("19_severe").classifier
rolling = importlib.import_module("21_severe_followup").rolling


def windows(q):
    """Training windows as (start, end) of the outcome time; all end before the quarter starts."""
    a = q.start_time
    m = lambda n: a - pd.DateOffset(months=n)
    return {"A": (m(6), a), "B": (m(12), a), "C": (m(24), m(12)), "D": (pd.Timestamp("2018-01-01"), a)}


def split_window(origin, start, end):
    """Rows whose origin and outcome lie in the window; every fifth week is held out, and rows that cross a week boundary go."""
    out = origin + pd.Timedelta(hours=H)
    ok = ((origin >= start) & (out < end)).to_numpy()
    w0, w1 = ((x - start) // pd.Timedelta(days=7) for x in (origin, out))
    held = (w0 % 5 == 4).to_numpy()
    same = (held == (w1 % 5 == 4).to_numpy())
    return np.flatnonzero(ok & same & ~held), np.flatnonzero(ok & same & held)


def load():
    t = pd.read_parquet("data/holdout.parquet")
    X = add_calendar(t[[c for c in t if c not in KEEP]], t["Datetime"], H)
    return t[KEEP], X


def frozen(names):
    fo, Xo, yo, _ = importlib.import_module("12_recent_forecast").load("data/era_old.parquet", H)
    O = split_masks(fo["Datetime"], H)
    a, b = (np.flatnonzero(O[k] & np.isfinite(yo)) for k in ("train", "gate"))
    assert set(names) == set(Xo)
    return list(Xo), classifier(Xo.iloc[a], (yo > 300)[a].astype(float), Xo.iloc[b], (yo > 300)[b].astype(float), SEED)


def train(part, parts):
    t0 = time.time()
    meta, X = load()
    y, now = meta["y"].to_numpy("float64"), X["aqi"].to_numpy("float64")
    e = {300: (y > 300).astype(float), 400: (y > 400).astype(float)}
    cols, old = frozen(X.columns)
    print(f"loaded {time.time() - t0:.0f}s", flush=True)
    per = meta["Datetime"].dt.to_period("Q")
    for k in range(part, len(QUARTERS), parts):
        q = QUARTERS[k]
        te = np.flatnonzero(per == q)
        rng = np.random.default_rng(SEED + k)
        W = {n: split_window(meta["Datetime"], *w) for n, w in windows(q).items()}
        n = min(SIZE, *(len(W[c][0]) for c in "ABC"))
        cal = W["A"][1]                                                        # starting data of the weekly map
        ev = np.r_[cal, te]
        out = meta.iloc[ev].assign(part=np.repeat(["calib", "test"], [len(cal), len(te)]), aqi=now[ev], quarter=str(q))
        out["frozen"] = old.predict(X[cols].iloc[ev], raw_score=True).astype("float32")
        note = []
        for name, (tr, ga) in W.items():
            m = SIZE_ALL if name == "D" else n
            tr = np.sort(rng.choice(tr, m, replace=False)) if len(tr) > m else tr
            ga = np.sort(rng.choice(ga, m // 4, replace=False)) if len(ga) > m // 4 else ga
            note.append(f"{name} {len(tr)} rate {e[300][tr].mean():.3f}")
            for lim in ((300, 400) if name in "AC" else (300,)):
                c = classifier(X.iloc[tr], e[lim][tr], X.iloc[ga], e[lim][ga], SEED)
                out[name if lim == 300 else f"{name}400"] = c.predict(X.iloc[ev], raw_score=True).astype("float32")
            if name in "AD":
                c = fit_lgb(X.iloc[tr], (y - now)[tr], X.iloc[ga], (y - now)[ga])
                out[f"point{name}"] = np.maximum(0, now[ev] + c.predict(X.iloc[ev])).astype("float32")
        out.to_parquet(f"data/holdout_{q}.parquet", index=False)
        print(q, len(te), " | ".join(note), f"{time.time() - t0:.0f}s", flush=True)


def ece(p, e, bins=20):
    """Expected calibration error over bins with equal numbers of forecasts."""
    b = np.array_split(np.argsort(p, kind="stable"), bins)
    return float(sum(len(i) * abs(p[i].mean() - e[i].mean()) for i in b) / len(p))


def score():
    sig = lambda s: 1 / (1 + np.exp(-s.astype(float)))
    P, meta = [], []
    for q in QUARTERS:
        d = pd.read_parquet(f"data/holdout_{q}.parquet")
        part, t, y = d["part"].to_numpy(), d["Datetime"].to_numpy(), d["y"].to_numpy(float)
        te, r = part == "test", {}
        for n in ("A", "B", "C", "D", "frozen", "pointA", "pointD"):
            s, e = d[n].to_numpy(float), (y > 300).astype(float)
            if not n.startswith("point"):
                r[n, "own"] = sig(s[te])
            r[n, "weekly"] = rolling(s, e, t, part, H)[te]
        # against the published AQI an operator would also refit the map on published outcomes
        pub = np.isfinite(d["y_pub"].to_numpy(float))
        for n in ("A", "C", "D", "frozen", "pointA"):
            v = np.full(len(d), np.nan)
            v[pub] = rolling(d[n].to_numpy(float)[pub], (d["y_pub"].to_numpy(float)[pub] > 300).astype(float), t[pub], part[pub], H)
            r[n, "weekly, published"] = v[te]
        for n in ("A400", "C400"):
            r[n, "own"] = sig(d[n].to_numpy(float)[te])
        P.append(pd.DataFrame(r))
        meta.append(d[te])
    P, M = pd.concat(P, ignore_index=True), pd.concat(meta, ignore_index=True)
    rows, fold = [], []
    new = (M["first"] >= pd.Timestamp("2019-01-01")).to_numpy()
    mon = M["Datetime"].dt.month
    season = np.select([mon.isin([12, 1, 2]), mon.isin([3, 4, 5]), mon.isin([6, 7, 8, 9])], ["Winter", "Spring", "Monsoon"], "Post-monsoon")
    t = M["Datetime"].to_numpy()
    for truth, col in (("computed AQI", "y"), ("published AQI", "y_pub")):
        ok = np.isfinite(M[col].to_numpy(float))
        for lim in (300, 400):
            e = (M[col].to_numpy(float) > lim).astype(float)
            sq = {c: (P[c].to_numpy() - e) ** 2 for c in P if (c[0].endswith("400")) == (lim == 400) and (truth == "published AQI" or c[1] != "weekly, published")}
            comps = {("C", "own"): ("A", "own"), ("frozen", "own"): ("pointA", "weekly"), ("B", "own"): ("A", "own"), ("D", "own"): ("A", "own"), ("A", "weekly"): ("A", "own"), ("frozen", "weekly, published"): ("pointA", "weekly, published"), ("C400", "own"): ("A400", "own")}
            if truth == "published AQI" and lim == 300:                                  # second hypothesis with maps refitted on published outcomes
                sq["frozen", "own, against refitted"] = sq["frozen", "own"]
                P["frozen", "own, against refitted"] = P["frozen", "own"]
                comps["frozen", "own, against refitted"] = ("pointA", "weekly, published")
            for c in sq:
                i = np.flatnonzero(ok)
                r = {"truth": truth, "limit": lim, "model": c[0], "map": c[1], "hours": len(i), "event_rate": e[i].mean(), "mean_prob": P[c].to_numpy()[i].mean(), "brier": sq[c][i].mean(), "ece": ece(P[c].to_numpy()[i], e[i]), **murphy(P[c].to_numpy()[i], e[i])}
                if c in comps:
                    v = (sq[c] - sq[comps[c]])[i]
                    lo = week_bootstrap(t[i], v)
                    r.update(against=" ".join(comps[c]), diff=lo[0], low95=lo[1], high95=lo[2])
                    a = week_bootstrap(t[i], v, n=20000, seed=1)                    # 97.5 % interval, for Holm's first step over two tests
                    _, g = np.unique(t[i].astype("datetime64[W]"), return_inverse=True)
                    s, n = np.bincount(g, v), np.bincount(g)
                    b = np.random.default_rng(2).integers(0, len(s), (20000, len(s)))
                    b = s[b].sum(1) / n[b].sum(1)
                    r["p"] = max(2 * min((b >= 0).mean(), (b <= 0).mean()), 1 / 20000)
                    j = i[new[i]]
                    r["diff_new"], r["new_low"], r["new_high"] = week_bootstrap(t[j], (sq[c] - sq[comps[c]])[j])
                    assert abs(a[0] - lo[0]) < 1e-9
                rows.append(r)
            if lim == 300:
                for key, g in (("quarter", M["quarter"].to_numpy()), ("season", season), ("stations", np.where(new, "First data after 2018", "Older stations"))):
                    for k in np.unique(g):
                        i = np.flatnonzero(ok & (g == k))
                        fold.append({"truth": truth, "by": key, "group": k, "hours": len(i), "event_rate": e[i].mean(), **{" ".join(c): sq[c][i].mean() for c in sq},
                                     **({"MAE persistence": np.abs(M["aqi"] - M["y"]).to_numpy()[i].mean(), "MAE A": np.abs(M["pointA"] - M["y"]).to_numpy()[i].mean(), "MAE D": np.abs(M["pointD"] - M["y"]).to_numpy()[i].mean()} if col == "y" else {})})
    R = pd.DataFrame(rows)
    main = (R["truth"] == "computed AQI") & (R["limit"] == 300) & (R["map"] == "own") & R["model"].isin(["C", "frozen"])
    p = R.loc[main, "p"].sort_values()
    R.loc[p.index, "p_holm"] = np.minimum(1, np.maximum.accumulate(p.to_numpy() * [2, 1]))
    R.to_csv("results/holdout.csv", index=False)
    pd.DataFrame(fold).to_csv("results/holdout_groups.csv", index=False)
    pd.concat([M[["quarter", "Datetime", "y", "y_pub"]].reset_index(drop=True), P.set_axis([" ".join(c) for c in P], axis=1)], axis=1).assign(week=lambda d: d["Datetime"].dt.to_period("W-SUN").dt.start_time, observed=lambda d: d["y"] > 300) \
        .groupby("week")[["observed", "A own", "C own", "frozen own", "pointA weekly"]].mean().to_csv("results/holdout_weekly.csv")
    print(R.round(4).to_string())
    print(pd.DataFrame(fold).query("truth == 'computed AQI'").round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    score() if a.score else train(a.part, a.parts)
