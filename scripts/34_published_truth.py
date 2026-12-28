"""Score the 24 h risk forecasts of the winter test and of July to December 2026 against the AQI that CPCB published.

Maps are refitted on published outcomes; the models themselves are unchanged. Also gives calibration error, F1 and PR-AUC for both outcomes.
"""
import importlib

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from aqi.severe import murphy, week_bootstrap

W, C, M = (importlib.import_module(k) for k in ("23_winter_test", "24_aqi_checks", "30_fetch_cpcb"))
ece = importlib.import_module("31_holdout").ece
HYB, GFS, OLD, OLDP = W.HYB, W.SEV, W.OLD, W.OLDP
KEY = ["StationId", "Datetime"]


def best_f1(p, e):
    o = np.argsort(-p, kind="stable")
    tp = np.cumsum(e[o])
    f = 2 * tp / (np.arange(1, len(p) + 1) + e.sum())
    return p[o][np.argmax(f)]


def f1(p, e, cut):
    hit = p >= cut
    return 2 * (hit & (e == 1)).sum() / (hit.sum() + e.sum())


def load(period):
    if period == "winter":
        return pd.read_parquet("data/winter_h24.parquet")
    d = pd.read_parquet("data/severe_raw_2026_h24.parquet")
    d["StationId"] = d["StationId"].astype(str)
    o = pd.read_parquet("data/old_on_2026_h24.parquet").astype({"StationId": str})
    return d.merge(o, on=KEY, how="left", validate="1:1")


def main():
    ids = C.names()
    pub = M.published(list(ids))
    pub["StationId"] = pub["StationId"].map(ids)
    pub["Datetime"] -= pd.Timedelta(hours=24)
    rows = []
    for period in ("winter", "2026"):
        d = load(period).merge(pub, on=KEY, how="left")
        for truth, y in (("computed AQI", d["y"].to_numpy(float)), ("published AQI", d["pub"].to_numpy(float))):
            ok = d["pub"].notna().to_numpy()                                              # the same hours for both outcomes
            z, y = d[ok], y[ok]
            part, t, e = z["part"].to_numpy(), z["Datetime"].to_numpy(), (y > 300).astype(float)
            te = part == "test"
            jobs = [(HYB, "weekly"), (HYB, "fixed"), (GFS, "own"), (GFS, "weekly"), (OLD, "own"), (OLD, "weekly"), (OLDP, "weekly")]
            sq, res = {}, {}
            for name, how in jobs:
                r, q = [], []
                for c in [c for c in z if c.startswith(name + "|")]:
                    s = z[c].to_numpy(float)
                    p = W.rolling(s, e, t, part, 24)[te] if how == "weekly" else 1 / (1 + np.exp(-s[te])) if how == "own" else W.calibrate(s[~te], e[~te]).predict(s[te])
                    cut = best_f1(s[~te], e[~te])                                         # threshold from the calibration blocks
                    x = {"brier": np.mean((p - e[te]) ** 2), "ece": ece(p, e[te]), **murphy(p, e[te]), "mean_prob": p.mean(), "pr_auc": average_precision_score(e[te], s[te]), "f1": f1(s[te], e[te], cut)}
                    if name in (HYB, OLDP):
                        x["mae"] = np.abs(np.maximum(0, s[te]) - y[te]).mean()
                    r.append(x)
                    q.append((p - e[te]) ** 2)
                sq[name, how], res[name, how] = np.mean(q, 0), {"seeds": len(q), **pd.DataFrame(r).mean().to_dict()}
            for k in jobs:
                lo = week_bootstrap(t[te], sq[k] - sq[HYB, "weekly"])
                rows.append({"period": period, "truth": truth, "model": k[0], "map": k[1], "hours": int(te.sum()), "event_rate": e[te].mean(), **res[k], "diff": lo[0], "low95": lo[1], "high95": lo[2]})
    R = pd.DataFrame(rows)
    R.to_csv("results/published_truth.csv", index=False)
    print(R.drop(columns=["uncertainty"]).round(4).to_string())


if __name__ == "__main__":
    main()
