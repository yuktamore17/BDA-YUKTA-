"""Two checks asked for in review: hourly PM2.5 as target, and LightGBM on a GRU-sized sample."""
import argparse
import importlib

import numpy as np
import pandas as pd

from aqi.config import SEED
from aqi.experts import fit_lgb
from aqi.metrics import block_bootstrap_diff, scores

load = importlib.import_module("03_forecast").load


def pm25(h):
    """PM2.5 one hour at a time: unlike the AQI, it is not a running average."""
    meta, X, _, M = load(h)
    s = pd.read_csv("data/station_hour.csv", parse_dates=["Datetime"], usecols=["StationId", "Datetime", "PM2.5"])
    s = s.dropna().set_index(["StationId", "Datetime"])["PM2.5"]
    at = lambda hours: s.reindex(pd.MultiIndex.from_arrays([meta["StationId"], meta["Datetime"] + pd.Timedelta(hours=hours)])).to_numpy("float64")
    y, now, day = at(h), at(0), at(h - 24 * int(np.ceil(h / 24)))         # latest known value at the same clock hour
    ok = np.isfinite(y) & np.isfinite(now)
    I = {k: np.flatnonzero(np.asarray(M[k]) & ok) for k in ("train", "gate", "test")}
    m = fit_lgb(X.iloc[I["train"]], (y - now)[I["train"]], X.iloc[I["gate"]], (y - now)[I["gate"]])
    t = I["test"]
    p = np.maximum(0, now[t] + m.predict(X.iloc[t]))
    day = np.where(np.isfinite(day[t]), day[t], now[t])
    rows = [{"horizon": h, "model": k, "rows": len(t), **scores(y[t], v)} for k, v in (("Persistence", now[t]), ("Same hour, last known day", day), ("LightGBM", p))]
    best = min(rows[:2], key=lambda r: r["MAE"])["model"]
    ci = block_bootstrap_diff(y[t], p, now[t] if best == "Persistence" else day, meta["Datetime"].iloc[t].to_numpy())
    pd.DataFrame(rows).assign(best_reference=best, diff=ci[0], low=ci[1], high=ci[2]).to_csv(f"results/pm25_h{h}.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(), best, np.round(ci, 2), flush=True)


def sample(h, n=300_000):
    _, X, y, M = load(h)
    now = X["aqi"].to_numpy("float64")
    tr, ga, te = (np.flatnonzero(M[k]) for k in ("train", "gate", "test"))
    tr = np.sort(np.random.default_rng(SEED).choice(tr, n, replace=False))
    m = fit_lgb(X.iloc[tr], (y - now)[tr], X.iloc[ga], (y - now)[ga])
    r = {"horizon": h, "model": "LightGBM (300,000 rows)", **scores(y[te], np.maximum(0, now[te] + m.predict(X.iloc[te])))}
    pd.DataFrame([r]).to_csv(f"results/lgb_sample_h{h}.csv", index=False)
    print(r, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["pm25", "sample"], required=True)
    ap.add_argument("--horizon", type=int, required=True)
    a = ap.parse_args()
    {"pm25": pm25, "sample": sample}[a.part](a.horizon)
