"""Compare the proposed intervals with published adaptive methods on the 2019-2020 test year.

All methods share the raw quantile bands, the calibration blocks, the feedback delay and the
way the step size is chosen (replaying the calibration blocks). Intervals come from resampling weeks.
"""
import argparse

import numpy as np
import pandas as pd

from aqi.config import ALPHA
from aqi.conformal import cqr_score, hour_index, published_offsets
from aqi.features import bucketize

RATES = (.0001, .0002, .0005, .001, .002, .005, .01, .02, .05)
GRID = {"aci": [(r, 1) for r in RATES], "pi": [(r, k) for r in RATES for k in (.03, .1, .3, 1)]}   # step size, integrator weight
OURS = "Proposed (tracking, per category)"


def winkler(y, l, u):
    return u - l + 2 / ALPHA * (np.maximum(l - y, 0) + np.maximum(y - u, 0))


def main(h):
    old = pd.read_parquet(f"data/raw_band_h{h}.parquet")
    p = pd.read_parquet(f"data/interval_h{h}.parquet")
    parts = {k: old[old["part"] == k] for k in ("gate", "calib")}
    parts["test"] = p.rename(columns={"lo|Raw quantiles": "lo", "hi|Raw quantiles": "hi"})
    D = {k: (d["y"].to_numpy(float), d["lo"].to_numpy(float), d["hi"].to_numpy(float), bucketize(d["aqi"]), hour_index(d["Datetime"])) for k, d in parts.items()}
    s = {k: cqr_score(*v[:3]) for k, v in D.items()}
    band = lambda k, q: (np.maximum(0, D[k][1] - q), np.maximum(np.maximum(0, D[k][1] - q), D[k][2] + q))
    split = lambda k, g: [s[k][g(D[k][3]) == r] if (g(D[k][3]) == r).sum() >= 50 else s[k] for r in range(6)]
    out, rates = {}, {}
    for tag, g in (("one margin", lambda r: r * 0), ("per category", lambda r: r)):
        for m, name in (("aci", "Adaptive conformal inference"), ("pi", "Conformal PID (without scorecaster)")):
            trial = {x: winkler(D["calib"][0], *band("calib", published_offsets(
                s["calib"], g(D["calib"][3]), D["calib"][4], h, split("gate", g), ALPHA, x[0], m, x[1]))).mean() for x in GRID[m]}
            x = rates[f"{name}, {tag}"] = min(trial, key=trial.get)
            out[f"{name}, {tag}"] = band("test", published_offsets(s["test"], g(D["test"][3]), D["test"][4], h, split("calib", g), ALPHA, x[0], m, x[1]))
    out["Static, one margin"] = tuple(p[f"{e}|Static, pooled"].to_numpy(float) for e in ("lo", "hi"))
    out[OURS] = tuple(p[f"{e}|Adaptive, regime"].to_numpy(float) for e in ("lo", "hi"))

    y, cat = D["test"][0], D["test"][3]
    _, wk = np.unique(p["Datetime"].to_numpy().astype("datetime64[W]"), return_inverse=True)
    W = wk.max() + 1
    draw = np.random.default_rng(0).multinomial(W, np.full(W, 1 / W), 1000)
    n_wc = np.bincount(wk * 6 + cat, minlength=W * 6).reshape(W, 6)
    N = draw @ n_wc
    T = {}
    for k, (l, u) in out.items():
        w, hit = winkler(y, l, u), (y >= l) & (y <= u)
        cw = np.bincount(wk * 6 + cat, hit, W * 6).reshape(W, 6)
        gap = np.abs(cw.sum(0) / n_wc.sum(0) - .9).max()
        with np.errstate(invalid="ignore", divide="ignore"):
            boot_gap = np.nanmax(np.abs(draw @ cw / N - .9), axis=1)
        T[k] = dict(coverage=hit.mean(), width=(u - l).mean(), winkler=w.mean(), gap=gap, gap_low=np.percentile(boot_gap, 2.5),
                    gap_high=np.percentile(boot_gap, 97.5), boot_w=draw @ np.bincount(wk, w, W) / N.sum(1), boot_gap=boot_gap, rate=rates.get(k, (None,))[0], ki=rates[k][1] if "PID" in k else None)
    rows = []
    for k, r in T.items():
        for key, c in (("winkler", "boot_w"), ("gap", "boot_gap")):
            r[f"{key}_diff"] = r[key] - T[OURS][key]
            r[f"{key}_diff_low"], r[f"{key}_diff_high"] = np.percentile(T[k][c] - T[OURS][c], [2.5, 97.5])
        rows.append({"horizon": h, "method": k, **{a: b for a, b in r.items() if not a.startswith("boot")}})
    d = pd.DataFrame(rows)
    d.to_csv(f"results/interval_published_h{h}.csv", index=False)
    print(d.drop(columns=["horizon"]).round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, required=True)
    main(ap.parse_args().horizon)
