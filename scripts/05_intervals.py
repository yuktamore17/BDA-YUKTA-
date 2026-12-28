"""90 % prediction intervals for one horizon: pooled vs per-regime, static vs adaptive."""
import argparse
import importlib

import numpy as np
import pandas as pd

from aqi.config import ALPHA
from aqi.conformal import adaptive_offsets, cqr_score, hour_index, static_offsets
from aqi.experts import fit_lgb
from aqi.features import bucketize
from aqi.metrics import interval_scores

load = importlib.import_module("03_forecast").load


def main(h):
    meta, X, y, M = load(h)
    now = X["aqi"].to_numpy("float64")
    tr, ga, ca, te = (np.flatnonzero(M[k]) for k in ("train", "gate", "calib", "test"))
    lo, hi = (now + fit_lgb(X.iloc[tr], y[tr] - now[tr], X.iloc[ga], y[ga] - now[ga],
                            objective="quantile", alpha=a, rounds=600).predict(X)
              for a in (ALPHA / 2, 1 - ALPHA / 2))
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    score, clock = cqr_score(y, lo, hi), hour_index(meta["Datetime"])
    band = lambda i, q: (np.maximum(0, lo[i] - q), np.maximum(0, hi[i] + q))
    out = meta.iloc[te].assign(y=y[te], aqi=now[te])
    rows = []

    def record(name, q, lr=None):
        l, u = band(te, q)
        u = np.maximum(l, u)
        rows.append({"method": name, "horizon": h, "lr": lr, **interval_scores(y[te], l, u, ALPHA)})
        out[f"lo|{name}"], out[f"hi|{name}"] = l, u

    record("Raw quantiles", np.zeros(len(te)))
    for tag, reg in (("pooled", np.zeros(len(y), int)), ("regime", bucketize(now))):
        # step size: replay the calibration blocks from gate-block offsets (no test data)
        start = static_offsets(score[ga], reg[ga], ALPHA)
        trial = {lr: interval_scores(y[ca], *band(ca, adaptive_offsets(
            score[ca], reg[ca], clock[ca], h, start, ALPHA, lr)), ALPHA)["winkler"]
            for lr in (0.25, 0.5, 1, 2, 4, 8)}
        lr = min(trial, key=trial.get)
        q0 = static_offsets(score[ca], reg[ca], ALPHA)
        record(f"Static, {tag}", q0[reg[te]])
        record(f"Adaptive, {tag}", adaptive_offsets(score[te], reg[te], clock[te], h, q0, ALPHA, lr), lr)
    # raw bands of the 2019 blocks, for the comparison with published methods (script 16)
    old = np.r_[ga, ca]
    meta.iloc[old].assign(y=y[old], aqi=now[old], lo=lo[old], hi=hi[old], part=np.repeat(["gate", "calib"], [len(ga), len(ca)])
                          ).to_parquet(f"data/raw_band_h{h}.parquet")
    r = pd.DataFrame(rows)
    r.to_csv(f"results/interval_h{h}.csv", index=False)
    num = out.select_dtypes("float64").columns
    out[num] = out[num].astype("float32")
    out.to_parquet(f"data/interval_h{h}.parquet")
    print(r.round(3).to_string(), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, required=True)
    main(ap.parse_args().horizon)
