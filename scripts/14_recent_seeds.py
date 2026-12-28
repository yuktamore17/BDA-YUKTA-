"""Repeat the 2026 point forecasts of script 12 for one seed, and keep calibration forecasts.

    python scripts/14_recent_seeds.py --horizon 24 --seed 0      # seed 0 repeats script 12
    python scripts/14_recent_seeds.py --summary                  # after seeds 0, 1 and 2
"""
import argparse
import importlib
import time

import numpy as np
import pandas as pd

from aqi.config import HORIZONS, SEED
from aqi.experts import WideDeep, fit_lgb
from aqi.metrics import block_bootstrap_diff, scores
from aqi.recent import UPWIND, WEATHER, recent_masks
from aqi.splits import split_masks

load = importlib.import_module("12_recent_forecast").load
MODELS = ["Persistence", "Frozen 2015-18", "Retrained 2025-26", "+ weather", "+ weather + upwind", "Wide & Deep (full)", "Hybrid (full)"]
PAIRS = [("Frozen 2015-18", "Persistence"), ("Retrained 2025-26", "Frozen 2015-18"), ("+ weather", "Retrained 2025-26"),
         ("+ weather + upwind", "+ weather"), ("Hybrid (full)", "+ weather + upwind"), ("Hybrid (full)", "Frozen 2015-18")]


def run(h, s):
    t0, seed = time.time(), SEED + s
    fo, Xo, yo, no = load("data/era_old.parquet", h)
    M = split_masks(fo["Datetime"], h)
    O = {k: np.flatnonzero(M[k] & np.isfinite(yo)) for k in ("train", "gate", "calib")}
    base = list(Xo.columns)
    frozen = fit_lgb(Xo.iloc[O["train"]], (yo - no)[O["train"]], Xo.iloc[O["gate"]], (yo - no)[O["gate"]], random_state=seed)
    c = O["calib"]
    old = fo.loc[c, ["StationId", "Datetime"]].assign(y=yo[c], aqi=no[c], part="calib 2019")
    old["Frozen 2015-18"] = np.maximum(0, no[c] + frozen.predict(Xo.iloc[c]))
    del fo, Xo
    f, X, y, now = load("data/era_recent.parquet", h)
    R = {k: np.flatnonzero(v & np.isfinite(y)) for k, v in recent_masks(f["Datetime"], h).items()}
    tr, ga, ev = R["train"], R["gate"], np.r_[R["calib"], R["test"]]
    d = y - now
    out = f.loc[ev, ["StationId", "Datetime"]].assign(y=y[ev], aqi=now[ev], part=np.repeat(["calib 2026", "test"], [len(R["calib"]), len(R["test"])]))
    out["Persistence"] = now[ev]
    out["Frozen 2015-18"] = np.maximum(0, now[ev] + frozen.predict(X[base].iloc[ev]))
    full = base + WEATHER + UPWIND
    for k, cols in {"Retrained 2025-26": base, "+ weather": base + WEATHER, "+ weather + upwind": full}.items():
        m = fit_lgb(X[cols].iloc[tr], d[tr], X[cols].iloc[ga], d[ga], random_state=seed)
        out[k] = np.maximum(0, now[ev] + m.predict(X[cols].iloc[ev]))
    ag, hr = f["Agency"].to_numpy(), (f["Datetime"] + pd.Timedelta(hours=h)).dt.hour.to_numpy()
    n = WideDeep(seed).fit(X[full].iloc[tr], ag[tr], hr[tr], d[tr], X[full].iloc[ga], ag[ga], hr[ga], d[ga])
    out["Wide & Deep (full)"] = np.maximum(0, now[ev] + n.predict(X[full].iloc[ev], ag[ev], hr[ev]))
    out["Hybrid (full)"] = (out["+ weather + upwind"] + out["Wide & Deep (full)"]) / 2
    pd.concat([out, old]).to_parquet(f"data/recent_seed{s}_h{h}.parquet", index=False)
    print(f"h={h} seed={s} done {time.time() - t0:.0f}s", flush=True)


def summary(h):
    P = [pd.read_parquet(f"data/recent_seed{s}_h{h}.parquet").query("part == 'test'") for s in range(3)]
    y = P[0]["y"].to_numpy(float)
    rows = [{"model": k, **scores(y, p[k])} for p in P for k in MODELS]
    (pd.DataFrame(rows).groupby("model", sort=False).mean().reset_index().assign(horizon=h)[["horizon", "model", "MAE", "RMSE", "R2"]]
     .to_csv(f"results/recent_point_h{h}.csv", index=False))
    # absolute errors averaged over seeds, then resampled by week
    err = {k: np.mean([np.abs(p[k].to_numpy(float) - y) for p in P], axis=0) for k in MODELS}
    pd.DataFrame([{"horizon": h, "A": a, "B": b, **dict(zip(("diff", "low", "high"), block_bootstrap_diff(
        np.zeros(len(y)), err[a], err[b], P[0]["Datetime"].to_numpy())))} for a, b in PAIRS]).to_csv(f"results/recent_significance_h{h}.csv", index=False)
    print(pd.read_csv(f"results/recent_point_h{h}.csv").round(3).to_string())
    print("seed spread of MAE", pd.DataFrame(rows).groupby("model").MAE.agg(np.ptp).round(3).to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        for h in HORIZONS:
            summary(h)
    else:
        run(a.horizon, a.seed)
