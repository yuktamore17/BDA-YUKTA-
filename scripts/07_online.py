"""Delay-aware online combination: tune on the 2019 calibration blocks, run once on test."""
import argparse
import itertools
import json

import numpy as np
import pandas as pd

from aqi.config import HORIZONS
from aqi.conformal import hour_index
from aqi.features import bucketize
from aqi.online import online_combine

EXPERTS = ["Persistence", "Climatology", "LightGBM", "Wide & Deep"]
STRONG = ["LightGBM", "Wide & Deep"]
NAME = "Online hybrid"


def groups(p, kind):
    if kind == "global":
        return np.zeros(len(p), int)
    return bucketize(p["aqi"]) if kind == "regime" else pd.factorize(p["StationId"])[0]


def run(p, h, group, experts, eta, gamma, lr):
    cols = EXPERTS if experts == "all" else STRONG
    return online_combine(p["y"], p[cols], groups(p, group), hour_index(p["Datetime"]), h, eta, gamma, lr)


def main(h):
    c, t = pd.read_parquet(f"data/calib_h{h}.parquet"), pd.read_parquet(f"data/pred_h{h}.parquet")
    grid = [dict(group=g, experts=e, eta=eta, gamma=gm, lr=lr) for g, e, eta, gm, lr in itertools.product(
        ("global", "regime", "station"), ("strong", "all"), (0, .003, .01, .03), (.98, .995), (0, .1, .3, 1.0))
        if not (eta == 0 and (gm != .98 or e == "all"))]
    mae = lambda p, q: float(np.abs(q - p["y"]).mean())
    tuned = [mae(c, run(c, h, **g)[0]) for g in grid]
    best = grid[int(np.argmin(tuned))]
    pd.DataFrame(grid).assign(calib_MAE=tuned).sort_values("calib_MAE").to_csv(f"results/online_tuning_h{h}.csv", index=False)
    t[NAME], W = run(t, h, **best)
    # what each part contributes, with the same tuned settings
    t["Online: weights only"] = run(t, h, **{**best, "lr": 0})[0]
    t["Online: bias only"] = run(t, h, **{**best, "eta": 0, "experts": "strong"})[0]
    t.to_parquet(f"data/online_h{h}.parquet")
    m = {k: round(mae(t, t[k]), 3) for k in ("Equal average", "Online: weights only", "Online: bias only", NAME)}
    json.dump({"horizon": h, "chosen": best, "calib_MAE": min(tuned),
               "calib_MAE_equal_average": mae(c, c[STRONG].mean(axis=1)), "test_MAE": m,
               "mean_weights": dict(zip(EXPERTS if best["experts"] == "all" else STRONG, W.mean(0).round(3).tolist()))},
              open(f"results/online_h{h}.json", "w"), indent=1)
    print(h, best, m, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, choices=HORIZONS, required=True)
    main(ap.parse_args().horizon)
