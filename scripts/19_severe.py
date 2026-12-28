"""Train and score the severe-pollution models of PROTOCOL.md.

    python scripts/19_severe.py --period 2019 --horizon 24     # 2015-2018 training, 2019-2020 test
    python scripts/19_severe.py --period 2026 --horizon 24     # 2025-2026 training, July-December 2026 test
"""
import argparse
import importlib
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from aqi.config import SEED
from aqi.experts import LGB_PARAMS
from aqi.recent import geometry, recent_masks
from aqi.severe import GFS, LIMIT, REGION, calibrate, event_scores, gfs_windows, region_shares, week_bootstrap

WEIGHTS = (2, 4, 8)
RADIUS_KM = 300


def classifier(X, e, Xv, ev, seed):
    m = lgb.LGBMClassifier(n_estimators=800, **{**LGB_PARAMS, "learning_rate": .05, "num_leaves": 63, "random_state": seed})
    return m.fit(X, e, eval_set=[(Xv, ev)], eval_metric="binary_logloss", callbacks=[lgb.early_stopping(50, verbose=False)])


def load(period, h):
    if period == 2019:
        meta, X, y, M = importlib.import_module("03_forecast").load(h)
        s = meta.drop_duplicates("StationId").sort_values("StationId")["State"].to_numpy()
        near = s[:, None] == s[None]
        cur = [pd.read_parquet(f"data/{n}_h{h}.parquet", columns=["StationId", "Datetime", "LightGBM", "Wide & Deep"]) for n in ("calib", "pred")]
        cur = [pd.concat(cur).assign(Hybrid=lambda d: d[["LightGBM", "Wide & Deep"]].mean(axis=1))]
    else:
        f, X, y, _ = importlib.import_module("12_recent_forecast").load("data/era_recent.parquet", h)
        meta, M = f[["StationId", "Datetime"]], recent_masks(f["Datetime"], h)
        st = json.load(open("data/recent_stations.json"))
        ids = np.sort(meta["StationId"].unique())
        dist, _ = geometry(*(np.array([st[str(i)][k] for i in ids]) for k in ("lat", "lon")))
        near = dist < RADIUS_KM
        cur = [pd.read_parquet(f"data/recent_seed{k}_h{h}.parquet").query("part != 'calib 2019'").rename(columns={"Hybrid (full)": "Hybrid"}) for k in range(3)]
        X = pd.concat([X, gfs_windows(meta, h)], axis=1)
    X = pd.concat([X, region_shares(meta, X["aqi"].to_numpy(), near)], axis=1)
    return meta, X, y, {k: np.flatnonzero(v & np.isfinite(y)) for k, v in M.items()}, cur


def main(period, h, seeds, raw_only=False):
    t0 = time.time()
    meta, X, y, M, cur = load(period, h)
    tr, ga, ca, te = (M[k] for k in ("train", "gate", "calib", "test"))
    now = X["aqi"].to_numpy("float64")
    event = (y > LIMIT).astype(float)
    base = [c for c in X if c not in REGION + GFS]
    sets = {"Exceedance model": base, "+ regional inputs": base + REGION}
    if period == 2026:
        sets["+ weather forecasts"] = base + REGION + GFS
    print(period, h, {k: (len(v), int(event[v].sum())) for k, v in M.items()}, f"{time.time() - t0:.0f}s", flush=True)
    low, yt, et, days = now[te] <= LIMIT, y[te], event[te], meta["Datetime"].to_numpy()[te]
    S, point, chosen = {}, {}, []                                    # S[model][seed] = (calib score, test score)

    def add(name, a, b):
        S.setdefault(name, []).append((np.asarray(a, float), np.asarray(b, float)))
    key = pd.MultiIndex.from_frame(meta[["StationId", "Datetime"]])
    for c in cur:
        v = c.set_index(["StationId", "Datetime"])["Hybrid"]
        a, b = v.reindex(key[ca]).to_numpy(), v.reindex(key[te]).to_numpy()
        assert np.isfinite(a).all() and np.isfinite(b).all()
        add("Current hybrid forecast", a, b)
        point.setdefault("Current hybrid forecast", []).append(b)
    add("Current AQI only", now[ca], now[te])
    for s in range(seeds):
        for name, cols in sets.items():
            m = classifier(X[cols].iloc[tr], event[tr], X[cols].iloc[ga], event[ga], SEED + s)
            add(name, *(m.predict(X[cols].iloc[i], raw_score=True) for i in (ca, te)))
            print(f"{name} seed {s} rounds {m.best_iteration_} {time.time() - t0:.0f}s", flush=True)
        if raw_only:
            continue
        # weighted point forecast: weight chosen by calibrated Brier score on the calibration blocks
        best = None
        for w in WEIGHTS:
            p = lgb.LGBMRegressor(objective="l1", n_estimators=800, **{**LGB_PARAMS, "random_state": SEED + s})
            wt = lambda i: np.where(y[i] > LIMIT, w, 1.0)
            p.fit(X[base].iloc[tr], (y - now)[tr], sample_weight=wt(tr), eval_set=[(X[base].iloc[ga], (y - now)[ga])], eval_sample_weight=[wt(ga)],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
            c = now[ca] + p.predict(X[base].iloc[ca])
            b = np.mean((calibrate(c, event[ca]).predict(c) - event[ca]) ** 2)
            if best is None or b < best[0]:
                best = (b, w, c, now[te] + p.predict(X[base].iloc[te]))
        chosen.append(best[1])
        add("Weighted point forecast", *best[2:])
        point.setdefault("Weighted point forecast", []).append(np.maximum(0, best[3]))
        print(f"weights {chosen} {time.time() - t0:.0f}s", flush=True)

    # raw scores of every seed, for the follow-up analysis
    raw = pd.concat([meta.iloc[i].assign(part=k, y=y[i], aqi=now[i]) for k, i in (("calib", ca), ("test", te))], ignore_index=True)
    if period == 2026:
        raw["hpbl"] = X["gfs_hpbl"].to_numpy()[np.r_[ca, te]]
    for name, runs in S.items():
        for s, (a, b) in enumerate(runs):
            raw[f"{name}|{s}"] = np.r_[a, b].astype("float32")
    raw.to_parquet(f"data/severe_raw_{period}_h{h}.parquet", index=False)
    if raw_only:
        return

    # alert budget: what the paper's calibrated rule fires on the same test hours
    a, b = S["Current hybrid forecast"][0]
    k = (now[ca] <= LIMIT) & (event[ca] == 1)
    d = np.sort(a[k])
    budget = int((b[low] >= d[max(int(np.floor(.2 * (len(d) + 1))) - 1, 0)]).sum())
    rows, sq, keep = [], {}, meta.iloc[te].assign(y=yt, aqi=now[te])
    for name, runs in S.items():
        r, q = [], []
        for a, b in runs:
            p = calibrate(a, event[ca]).predict(b)
            r.append({**event_scores(b, p, et, low, budget), "raw_brier": np.mean((1 / (1 + np.exp(-b)) - et) ** 2) if name in sets else np.nan})
            q.append((p - et) ** 2)
            if len(q) == 1:
                keep[name] = p.astype("float32")
        sq[name] = np.mean(q, axis=0)
        rows.append({"period": period, "horizon": h, "model": name, "seeds": len(runs), **pd.DataFrame(r).mean().to_dict(), "budget": budget})
    d = pd.DataFrame(rows).set_index("model")
    for ref in ("Current hybrid forecast",):
        for name in S:
            for tag, i in (("", slice(None)), ("_low", low)):
                x = week_bootstrap(days[i], (sq[name] - sq[ref])[i])
                d.loc[name, [f"diff{tag}", f"diff{tag}_low95", f"diff{tag}_high95"]] = x
    for name, runs in point.items():
        d.loc[name, "MAE"] = np.mean([np.abs(p - yt).mean() for p in runs])
        d.loc[name, "MAE_severe"] = np.mean([np.abs(p - yt)[et == 1].mean() for p in runs])
        d.loc[name, "bias_severe"] = np.mean([(p - yt)[et == 1].mean() for p in runs])
    d["weights"] = str(chosen)
    d.reset_index().to_csv(f"results/severe_{period}_h{h}.csv", index=False)
    keep.to_parquet(f"data/severe_{period}_h{h}.parquet", index=False)
    print(d.drop(columns=["period", "horizon", "seeds", "event_rate", "weights"]).round(4).T.to_string())
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", type=int, choices=(2019, 2026), required=True)
    ap.add_argument("--horizon", type=int, required=True)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--raw-only", action="store_true", help="only write data/severe_raw_*.parquet, without the weighted forecast")
    a = ap.parse_args()
    main(a.period, a.horizon, a.seeds, a.raw_only)
