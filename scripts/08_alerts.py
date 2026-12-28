"""Early warning with a promised detection rate.

Task: the air is not yet Very Poor (AQI <= 300). Will it be above 300 in h hours?
An alert fires when the hybrid forecast exceeds a threshold. The threshold is set so
that at most 20 % of real events are missed, then tracked online with delayed feedback:
the interval rule applied to the score -forecast, with feedback from events only.
"""
import numpy as np
import pandas as pd

from aqi.conformal import adaptive_offsets, conformal_quantile, hour_index
from aqi.config import LOCKDOWN

MISS = 0.20
LIMIT = 300


def prep(path):
    p = pd.read_parquet(path)
    p = p[p.aqi <= LIMIT].reset_index(drop=True)
    return p, p[["LightGBM", "Wide & Deep"]].mean(axis=1).to_numpy(), (p.y > LIMIT).to_numpy()


def summary(fire, event):
    return {"detected": (fire & event).sum() / event.sum(), "precision": (fire & event).sum() / fire.sum(),
            "alert_share": fire.mean(), "events": int(event.sum())}


if __name__ == "__main__":
    rows, monthly = [], []
    for h in (6, 24, 72):
        c, fc, ec = prep(f"data/calib_h{h}.parquet")
        t, ft, et = prep(f"data/pred_h{h}.parquet")
        q0 = conformal_quantile(-fc[ec], MISS)
        track = lambda f, e, p, lr: adaptive_offsets(-f, np.zeros(len(f), int), hour_index(p.Datetime), h, [q0], MISS, lr, e)
        def pinball(lr):                                   # step size: calibration data only
            d = (-fc - track(fc, ec, c, lr))[ec]
            return np.maximum((1 - MISS) * d, -MISS * d).mean()
        lr = min((0.25, 0.5, 1, 2, 4, 8), key=pinball)
        rules = {"Forecast above 300": ft > LIMIT, "Static 80 % rule": ft >= -q0,
                 "Adaptive 80 % rule": ft >= -track(ft, et, t, lr)}
        for k, fire in rules.items():
            rows.append({"horizon": h, "rule": k, "lr": lr if "Adaptive" in k else None, "base_rate": et.mean(), **summary(fire, et)})
            for m, i in t.groupby(t.Datetime.dt.strftime("%Y-%m")).indices.items():
                if et[i].sum() >= 100:
                    monthly.append({"horizon": h, "rule": k, "month": m, **summary(fire[i], et[i])})
        print(h, "static threshold", round(-q0, 1), "events after lockdown", int(et[t.Datetime >= LOCKDOWN].sum()))
    pd.DataFrame(rows).to_csv("results/alerts.csv", index=False)
    pd.DataFrame(monthly).to_csv("results/alerts_monthly.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string())
    m = pd.DataFrame(monthly)
    print(m.assign(gap=(m.detected - .8).abs()).groupby(["horizon", "rule"]).gap.agg(["mean", "max"]).round(3))
