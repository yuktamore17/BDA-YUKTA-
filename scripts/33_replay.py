"""Replay July to December 2026 as a live system would see it: late readings, failed sensors, late outcomes, and computing cost.

Uses the LightGBM models trained on 2015-2018, which need only a station's own readings. Forecasts are issued every third hour.
"""
import importlib
import json
import resource
import time

import numpy as np
import pandas as pd

from aqi.config import SEED
from aqi.experts import fit_lgb
from aqi.features import add_calendar
from aqi.index import cpcb_aqi
from aqi.recent import GASES, base_features, drop_stuck, load_clean
from aqi.severe import week_bootstrap
from aqi.splits import split_masks

H, START = 24, pd.Timestamp("2026-07-01")
classifier = importlib.import_module("19_severe").classifier
rolling = importlib.import_module("21_severe_followup").rolling


def models():
    fo, Xo, yo, no = importlib.import_module("12_recent_forecast").load("data/era_old.parquet", H)
    O = split_masks(fo["Datetime"], H)
    a, b = (np.flatnonzero(O[k] & np.isfinite(yo)) for k in ("train", "gate"))
    t = time.time()
    c = classifier(Xo.iloc[a], (yo > 300)[a].astype(float), Xo.iloc[b], (yo > 300)[b].astype(float), SEED)
    t1 = time.time()
    p = fit_lgb(Xo.iloc[a], (yo - no)[a], Xo.iloc[b], (yo - no)[b])
    return list(Xo), c, p, {"training rows": len(a), "train classifier (s)": t1 - t, "train point model (s)": time.time() - t1, "model files (MB)": sum(len(m.booster_.model_to_string()) for m in (c, p)) / 1e6}


def readings():
    ids = [int(i) for i in pd.read_parquet("data/era_recent_all.parquet", columns=["StationId"])["StationId"].unique()]
    w = load_clean("data/recent_hourly.parquet", ids)
    hours = pd.date_range(START - pd.Timedelta(days=12), w.index.levels[1].max(), freq="h")
    G, F = {}, {}
    for s, g in w.groupby(level=0):
        g = g.droplevel(0).reindex(hours)[GASES]
        G[s] = pd.DataFrame({v: drop_stuck(g[v], live=True) for v in GASES})          # what a live system would keep
        F[s] = pd.DataFrame({v: drop_stuck(g[v]) for v in GASES})                     # full cleaning, for outcomes
    return G, F


def lose_hours(share):
    def f(g, rng):
        return g.mask(np.repeat(rng.random(len(g))[:, None] < share, g.shape[1], 1))
    return f


def outages(cols, share, length):
    """Outages of random length (mean `length` hours) that cover about `share` of the time."""
    def f(g, rng):
        out, t = np.zeros(len(g), bool), 0
        while t < len(g):
            t += int(rng.exponential(length * (1 - share) / share)) + 1
            k = int(rng.exponential(length)) + 1
            out[t:t + k] = True
            t += k
        g = g.copy()
        g.loc[out, cols] = np.nan
        return g
    return f


def forecast(G, names, c, p, change=None, late=0):
    """Forecasts from damaged readings that arrive `late` hours late. The last AQI of the past 24 h stands in for a missing one."""
    rng, parts = np.random.default_rng(SEED), []
    for s, g in G.items():
        f = base_features(change(g, rng) if change else g)
        f["fresh"] = f["aqi"].notna()
        f["aqi"] = f["aqi"].ffill(limit=24)
        f = f.shift(late)
        f = f[(f.index >= START) & (f.index.hour % 3 == 0)]
        parts.append(f.assign(StationId=s).rename_axis("Datetime").reset_index())
    f = pd.concat(parts, ignore_index=True)
    f["fresh"] = f["fresh"].eq(True)
    ok = f["aqi"].notna().to_numpy()
    X = add_calendar(f[[k for k in f if k not in ("StationId", "Datetime", "fresh")]].astype("float32"), f["Datetime"], H)[names]
    f["point"], f["risk"] = np.nan, np.nan
    f.loc[ok, "point"] = np.maximum(0, X["aqi"].to_numpy(float)[ok] + p.predict(X[ok]))
    f.loc[ok, "risk"] = c.predict_proba(X[ok])[:, 1]
    return f[["StationId", "Datetime", "aqi", "fresh", "point", "risk"]]


def main():
    t0 = time.time()
    names, c, p, cost = models()
    G, F = readings()
    print(f"models and readings {time.time() - t0:.0f}s", flush=True)
    truth = pd.concat([cpcb_aqi(g).shift(-H).rename("y").rename_axis("Datetime").reset_index().assign(StationId=s) for s, g in F.items()])
    S = {"Complete and on time": {}, "Readings 1 h late": {"late": 1}, "Readings 3 h late": {"late": 3}, "Readings 6 h late": {"late": 6}, "Readings 12 h late": {"late": 12},
         "10% of station hours lost": {"change": lose_hours(.1)}, "30% of station hours lost": {"change": lose_hours(.3)}, "PM2.5 sensor down 20% of the time": {"change": outages(["PM2.5"], .2, 72)},
         "PM2.5 and PM10 down 20% of the time": {"change": outages(["PM2.5", "PM10"], .2, 72)}, "Whole station down 20% of the time": {"change": outages(GASES, .2, 72)}}
    rows, ref = [], None
    S["Cleaning that looks ahead (earlier tables)"] = {"data": F}
    for name, kw in S.items():
        f = forecast(kw.pop("data", G), names, c, p, **kw).merge(truth, on=["StationId", "Datetime"])
        f = f[f["y"].notna()].set_index(["StationId", "Datetime"]).sort_index()
        if ref is None:
            ref = f[f["risk"].notna()]
        f = f.reindex(ref.index)
        ok = f["risk"].notna().to_numpy()
        y, e = ref["y"].to_numpy()[ok], ref["y"].to_numpy()[ok] > 300
        sq, sq0 = (f["risk"].to_numpy()[ok] - e) ** 2, (ref["risk"].to_numpy()[ok] - e) ** 2
        d = week_bootstrap(ref.index.get_level_values(1).to_numpy()[ok], sq - sq0)
        hit = f["risk"].to_numpy()[ok] > .5
        rows.append({"scenario": name, "forecast issued": ok.mean(), "current AQI known": f["fresh"].eq(True).mean(), "MAE": np.abs(f["point"].to_numpy()[ok] - y).mean(), "MAE, same hours, complete data": np.abs(ref["point"].to_numpy()[ok] - y).mean(),
                     "Brier": sq.mean(), "Brier, same hours, complete data": sq0.mean(), "diff": d[0], "low95": d[1], "high95": d[2], "detected at 0.5": (hit & e).sum() / e.sum(), "precision at 0.5": (hit & e).sum() / hit.sum()})
        print(name, f"{time.time() - t0:.0f}s", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv("results/replay.csv", index=False)
    print(R.round(4).to_string())
    # outcomes that reach the weekly map late
    d = pd.read_parquet("data/winter_h24.parquet", columns=["Datetime", "part", "y", "Current hybrid forecast|0"])
    part, t, s, e = d["part"].to_numpy(), d["Datetime"].to_numpy(), d["Current hybrid forecast|0"].to_numpy(float), (d["y"].to_numpy(float) > 300).astype(float)
    te = part == "test"
    q = {k: (rolling(s, e, t, part, H + k * 24)[te] - e[te]) ** 2 for k in (0, 1, 7, 14, 28)}
    L = pd.DataFrame([{"extra delay (days)": k, "Brier": v.mean(), **dict(zip(("diff", "low95", "high95"), week_bootstrap(t[te], v - q[0])))} for k, v in q.items()])
    L.to_csv("results/late_outcomes.csv", index=False)
    print(L.round(4).to_string())
    # one issue hour for all stations, readings in memory
    W = {s: g.iloc[-(168 + 26):] for s, g in G.items()}
    tick = []
    for _ in range(5):
        a = time.time()
        f = pd.concat([base_features(g).iloc[[-1]] for g in W.values()])
        b = time.time()
        X = add_calendar(f.astype("float32"), pd.Series(f.index, index=f.index), H)[names]
        p.predict(X), c.predict_proba(X)
        tick.append((b - a, time.time() - b))
    cost.update({"stations": len(W), "features for one issue hour (s)": np.median([k[0] for k in tick]), "both predictions for one issue hour (s)": np.median([k[1] for k in tick]),
                 "peak memory of this run (GB)": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, "threads": int(__import__("os").environ.get("OMP_NUM_THREADS", 0))})
    json.dump(cost, open("results/computing_cost.json", "w"), indent=1)
    print(json.dumps(cost, indent=1))


if __name__ == "__main__":
    main()
