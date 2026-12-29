"""What the online margins did: their range, crossed intervals, feedback gaps, and coverage and width by category and station.

The rule bounds itself. The score max(l - y, y - u) lies between -(u - l)/2 and some S when AQI, l and u are bounded. A margin above S
is never missed, so it can only fall; a margin below -(u - l)/2 is always missed, so it can only rise. With feedback h hours
late, a margin can overshoot by at most the step size times h + 1.
"""
import numpy as np
import pandas as pd

from aqi.conformal import cqr_score, hour_index
from aqi.features import bucketize

CATS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]


def check(period, h, d, raw, sets):
    y, r, t = d["y"].to_numpy(float), bucketize(d["aqi"].to_numpy(float)), hour_index(d["Datetime"])
    s = cqr_score(y, *(d[c].to_numpy(float) for c in raw)) if raw else None
    top, cats = [], []
    for name, (lo, hi) in sets.items():
        l, u = d[lo].to_numpy(float), d[hi].to_numpy(float)
        hit = (y >= l) & (y <= u)
        q = u - d[raw[1]].to_numpy(float) if raw else np.full(len(d), np.nan)
        g = pd.DataFrame({"s": d["StationId"].to_numpy(), "hit": hit, "width": u - l}).groupby("s").agg(n=("hit", "size"), coverage=("hit", "mean"), width=("width", "mean")).query("n >= 500")
        top.append({"period": period, "horizon": h, "method": name, "coverage": hit.mean(), "width": (u - l).mean(), "crossed intervals": (u < l).mean(), "lowest margin": np.nanmin(q) if raw else np.nan, "highest margin": np.nanmax(q) if raw else np.nan, "negative margins": np.nanmean(q < 0) if raw else np.nan, "largest score": s.max() if raw else np.nan,
                    "stations": len(g), "station coverage 5%": g["coverage"].quantile(.05), "station coverage median": g["coverage"].median(), "station coverage 95%": g["coverage"].quantile(.95), "stations within 5 points": (np.abs(g["coverage"] - .9) <= .05).mean(), "stations below 80%": (g["coverage"] < .8).mean(), "station width 5%": g["width"].quantile(.05), "station width 95%": g["width"].quantile(.95)})
        for k in range(6):
            i = r == k
            f = np.unique(t[i])
            cats.append({"period": period, "horizon": h, "method": name, "category": CATS[k], "forecasts": i.sum(), "coverage": hit[i].mean(), "width": (u - l)[i].mean(), "median width": np.median((u - l)[i]), "hours with feedback": len(f), "longest gap without feedback (days)": np.diff(f).max() / 24, "lowest margin": np.nanmin(q[i]) if raw else np.nan, "highest margin": np.nanmax(q[i]) if raw else np.nan})
    return top, cats


if __name__ == "__main__":
    A, C = [], []
    for h in (24, 72):
        d = pd.read_parquet(f"data/interval_h{h}.parquet")
        x = check("2019-2020", h, d, ("lo|Raw quantiles", "hi|Raw quantiles"), {n: (f"lo|{n}", f"hi|{n}") for n in ("Static, pooled", "Static, regime", "Adaptive, pooled", "Adaptive, regime")})
        A += x[0]
        C += x[1]
        d = pd.read_parquet(f"data/recent_pred_h{h}.parquet").query("~live")
        x = check("2026", h, d, None, {n: (f"lo|{n}", f"hi|{n}") for n in ("Retrained, static", "Retrained, adaptive")})
        A += x[0]
        C += x[1]
    pd.DataFrame(A).to_csv("results/interval_checks.csv", index=False)
    pd.DataFrame(C).to_csv("results/interval_checks_category.csv", index=False)
    print(pd.DataFrame(A).round(3).T.to_string(), "\n", pd.DataFrame(C).query("method.str.contains('daptive')").round(3).to_string())
