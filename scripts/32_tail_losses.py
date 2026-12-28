"""Do tail-sensitive losses repair forecasts that run too low above 300? 24 h, one seed, inputs of the base model.

    python scripts/32_tail_losses.py --period 2019
"""
import argparse
import importlib
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from aqi.config import SEED
from aqi.experts import LGB_PARAMS
from aqi.severe import GFS, REGION

M19 = importlib.import_module("19_severe")


def f1_table(hit, e):
    tp = (hit & e).sum()
    pr, re = tp / max(hit.sum(), 1), tp / e.sum()
    return {"precision": pr, "recall": re, "F1": 2 * pr * re / max(pr + re, 1e-9)}


def main(period):
    t0 = time.time()
    meta, X, y, M, _ = M19.load(period, 24)
    X = X[[c for c in X if c not in REGION + GFS]]
    now, d = X["aqi"].to_numpy("float64"), y - X["aqi"].to_numpy("float64")
    tr, ga, ca, te = (M[k] for k in ("train", "gate", "calib", "test"))
    ev = np.r_[ca, te]
    n = len(ca)

    def fit(objective, weight=1.0, **kw):
        w = lambda i: np.where(y[i] > 300, weight, 1.0)
        m = lgb.LGBMRegressor(objective=objective, n_estimators=800, **{**LGB_PARAMS, **kw})
        m.fit(X.iloc[tr], d[tr], sample_weight=w(tr), eval_set=[(X.iloc[ga], d[ga])], eval_sample_weight=[w(ga)], callbacks=[lgb.early_stopping(50, verbose=False)])
        print(period, objective, kw, weight, f"{time.time() - t0:.0f}s", flush=True)
        return np.maximum(0, now[ev] + m.predict(X.iloc[ev]))

    F = {"Persistence": now[ev], "Median (absolute error)": fit("l1"), "Mean (squared error)": fit("l2"), "Absolute error, weight 4 above 300": fit("l1", 4.0)}
    for a in (.6, .7, .8, .9):
        F[f"Quantile {a}"] = fit("quantile", alpha=a)
    e = y[ev] > 300
    c = M19.classifier(X.iloc[tr], (y[tr] > 300).astype(float), X.iloc[ga], (y[ga] > 300).astype(float), SEED)
    p = c.predict_proba(X.iloc[ev])[:, 1]
    # the median, replaced by a high quantile where the classifier sees a risk above one half
    F["Median, quantile 0.7 if risk > 0.5"] = np.where(p > .5, F["Quantile 0.7"], F["Median (absolute error)"])
    rows = []
    T = slice(n, None)
    yt, et = y[te], e[T]
    for k, f in F.items():
        f = f[T]
        r = f - yt
        rows.append({"model": k, "MAE": np.abs(r).mean(), "RMSE": np.sqrt((r ** 2).mean()), "bias": r.mean(), "MAE above 300": np.abs(r[et]).mean(), "bias above 300": r[et].mean(), "bias above 400": r[yt > 400].mean(),
                     "bias if forecast above 300": r[f > 300].mean(), **f1_table(f > 300, et), "PR-AUC": average_precision_score(et, f)})
    pr, re, th = precision_recall_curve(e[:n], p[:n])
    cut = th[np.argmax(2 * pr[:-1] * re[:-1] / np.maximum(pr[:-1] + re[:-1], 1e-9))]                 # best F1 on the calibration blocks
    for name, t in (("Risk classifier, threshold 0.5", .5), (f"Risk classifier, threshold {cut:.2f} (best F1 on calibration)", cut)):
        rows.append({"model": name, **f1_table(p[T] > t, et), "PR-AUC": average_precision_score(et, p[T])})
    R = pd.DataFrame(rows)
    R.to_csv(f"results/tail_losses_{period}.csv", index=False)
    print(R.round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", type=int, required=True)
    main(ap.parse_args().period)
