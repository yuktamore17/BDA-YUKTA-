"""LightGBM, XGBoost and CatBoost with the same inputs, data and tuning budget, at 24 h.

Each library gets the same number of random settings, fitted on the same sample of training rows and
compared on the gate blocks. The best setting is refitted on all training rows.
"""
import argparse
import importlib
import os
import time

import catboost as cb
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from aqi.config import SEED
from aqi.recent import UPWIND, WEATHER
from aqi.severe import REGION, GFS

N = int(os.environ.get("OMP_NUM_THREADS", 2))
TRIES, SAMPLE = 6, 120_000


def draw(rng):
    return {"depth": int(rng.integers(5, 10)), "lr": float(rng.choice([.03, .05, .08])), "leaf": int(rng.choice([50, 200, 800])),
            "row": float(rng.choice([.6, .8, 1])), "col": float(rng.choice([.4, .7, 1])), "l2": float(rng.choice([1, 5, 20]))}


def model(lib, task, c, rounds):
    risk = task == "risk"
    if lib == "LightGBM":
        return (lgb.LGBMClassifier if risk else lgb.LGBMRegressor)(objective="binary" if risk else "l1", n_estimators=rounds, learning_rate=c["lr"], num_leaves=min(2 ** c["depth"] - 1, 255), min_child_samples=c["leaf"],
                                                                 subsample=c["row"], subsample_freq=1, colsample_bytree=c["col"], reg_lambda=c["l2"], n_jobs=N, verbosity=-1, random_state=SEED)
    if lib == "XGBoost":
        return (xgb.XGBClassifier if risk else xgb.XGBRegressor)(objective="binary:logistic" if risk else "reg:absoluteerror", n_estimators=rounds, learning_rate=c["lr"], max_depth=c["depth"], min_child_weight=c["leaf"] / (10 if risk else 1),
                                                               subsample=c["row"], colsample_bytree=c["col"], reg_lambda=c["l2"], tree_method="hist", n_jobs=N, random_state=SEED, early_stopping_rounds=50)
    return (cb.CatBoostClassifier if risk else cb.CatBoostRegressor)(loss_function="Logloss" if risk else "MAE", iterations=rounds, learning_rate=c["lr"], depth=min(c["depth"], 8), min_data_in_leaf=c["leaf"], bootstrap_type="Bernoulli",
                                                                    subsample=c["row"], rsm=c["col"], l2_leaf_reg=c["l2"], thread_count=N, random_seed=SEED, verbose=False, allow_writing_files=False, border_count=128)


def fit(lib, task, c, X, y, Xv, yv, rounds=800):
    m = model(lib, task, c, rounds)
    if lib == "LightGBM":
        return m.fit(X, y, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(50, verbose=False)])
    if lib == "XGBoost":
        return m.fit(X, y, eval_set=[(Xv, yv)], verbose=False)
    return m.fit(X, y, eval_set=(Xv, yv), early_stopping_rounds=50)


def raw(lib, task, m, X):
    if task == "point":
        return m.predict(X)
    p = np.clip(m.predict_proba(X)[:, 1], 1e-7, 1 - 1e-7).astype(float)
    return np.log(p / (1 - p))


def main(period, h=24):
    t0 = time.time()
    meta, X, y, M, _ = importlib.import_module("19_severe").load(period, h)
    now = X["aqi"].to_numpy("float64")
    base = [c for c in X if c not in REGION + GFS]
    if period == 2026:
        F = pd.read_parquet("data/era_recent.parquet", columns=WEATHER + UPWIND)
        assert len(F) == len(X)
        X = pd.concat([X.drop(columns=[c for c in F if c in X]), F.set_index(X.index)], axis=1)
        base = [c for c in base if c in X and c not in WEATHER + UPWIND]
    sets = {"point": base + (WEATHER + UPWIND if period == 2026 else []), "risk": base + REGION + (GFS if period == 2026 else [])}
    tr, ga, te = M["train"], M["gate"], M["test"]
    rng = np.random.default_rng(SEED)
    sub, val = rng.choice(tr, min(SAMPLE, len(tr)), replace=False), ga[::3]
    tries = [draw(rng) for _ in range(TRIES)]
    out, notes = meta.iloc[te][["StationId", "Datetime"]].assign(y=y[te], aqi=now[te]), []
    for task, cols in sets.items():
        z = (y > 300).astype(float) if task == "risk" else y - now
        A, V = X[cols].iloc[sub], X[cols].iloc[val]
        for lib in ("LightGBM", "XGBoost", "CatBoost"):
            def loss(c):
                s = raw(lib, task, fit(lib, task, c, A, z[sub], V, z[val], 300), V)
                return np.mean(np.logaddexp(0, s) - z[val] * s) if task == "risk" else np.abs(s - z[val]).mean()
            L = [loss(c) for c in tries]
            c = tries[int(np.argmin(L))]
            m = fit(lib, task, c, X[cols].iloc[tr], z[tr], X[cols].iloc[ga], z[ga])
            s = raw(lib, task, m, X[cols].iloc[te])
            out[f"{task}|{lib}"] = (np.maximum(0, now[te] + s) if task == "point" else s).astype("float32")
            notes.append({"period": period, "task": task, "library": lib, "best": min(L), "worst": max(L), **c})
            print(period, task, lib, np.round(L, 4), c, f"{time.time() - t0:.0f}s", flush=True)
    out.to_parquet(f"data/tuned_{period}.parquet", index=False)
    pd.DataFrame(notes).to_csv(f"results/tuning_{period}.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", type=int, choices=(2019, 2026), required=True)
    main(ap.parse_args().period)
