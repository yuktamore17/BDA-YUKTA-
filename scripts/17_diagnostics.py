"""Checks asked for in review: error by severity, by station, capped AQI, alerts per episode, the AQI formula."""
import json

import numpy as np
import pandas as pd

from aqi.conformal import conformal_quantile
from aqi.features import bucketize
from aqi.index import BREAKS, LEVELS

CATS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
HYB, OLD = "Hybrid (full)", "Frozen 2015-18"
LIMIT, MISS = 300, .20


def main_test(h, name="pred"):
    p = pd.read_parquet(f"data/{name}_h{h}.parquet", columns=["StationId", "Datetime", "y", "aqi", "LightGBM", "Wide & Deep"])
    p["Hybrid"] = p[["LightGBM", "Wide & Deep"]].mean(axis=1)
    return p


def recent(h, part):
    return pd.read_parquet(f"data/recent_seed0_h{h}.parquet", columns=["StationId", "Datetime", "y", "aqi", "part", OLD, HYB]).query("part == @part")


def severity(h):
    rows = []
    for period, d, models in (("2019-20", main_test(h), ["Hybrid"]), ("2026", recent(h, "test"), [OLD, HYB])):
        c = bucketize(d["y"].to_numpy(float))
        groups = [(n, c == k) for k, n in enumerate(CATS)] + [("Above 300", c >= 4)]
        for name, i in groups:
            r = {"horizon": h, "period": period, "category": name, "share": i.mean(), "Persistence": (d["aqi"] - d["y"])[i].abs().mean()}
            for m in models:
                e = (d[m] - d["y"])[i]
                rows.append({**r, "model": m, "MAE": e.abs().mean(), "bias": e.mean()})
    return rows


def stations(h):
    out = []
    for period, d, m in (("2019-20", main_test(h), "Hybrid"), ("2026", recent(h, "test"), OLD), ("2026", recent(h, "test"), HYB)):
        e = pd.DataFrame({"m": (d[m] - d["y"]).abs(), "p": (d["aqi"] - d["y"]).abs()}).groupby(d["StationId"]).mean()
        s = 1 - e["m"] / e["p"]
        out.append({"horizon": h, "period": period, "model": m, "stations": len(s), "better": int((s > 0).sum()), "median_skill": s.median(), "worst": s.min()})
    return out


def capped(h):
    d = main_test(h)
    y = d["y"].clip(upper=500)
    a, b = (d["Hybrid"].clip(upper=500) - y).abs().mean(), (d["aqi"].clip(upper=500) - y).abs().mean()
    return {"horizon": h, "share_above_500": float((d["y"] > 500).mean()), "skill": 1 - (d["Hybrid"] - d["y"]).abs().mean() / (d["aqi"] - d["y"]).abs().mean(), "skill_capped": 1 - a / b}


def runs(hours, gap=6):
    """Join hours at most `gap` apart into (start, end) runs."""
    hours = np.sort(hours)
    cut = np.flatnonzero(np.diff(hours) > gap)
    return np.c_[hours[np.r_[0, cut + 1]], hours[np.r_[cut, len(hours) - 1]]] if len(hours) else np.empty((0, 2), int)


def alerts(h):
    """An episode is a run of hours above 300. It counts as caught if an alert issued before it began
    was for an hour inside it. An alert run is false if none of its target hours was above 300."""
    rows = []
    for period, cal, d, m in (("2019-20", main_test(h, "calib"), main_test(h), "Hybrid"), ("2026", recent(h, "calib 2026"), recent(h, "test"), HYB),
                              ("2026", recent(h, "calib 2019"), recent(h, "test"), OLD)):
        c = cal[(cal["aqi"] <= LIMIT) & (cal["y"] > LIMIT)]
        t0 = -conformal_quantile(-c[m].to_numpy(float), MISS)
        t = d["Datetime"].to_numpy().astype("datetime64[h]").astype(int)
        low, high = (d["aqi"] <= LIMIT).to_numpy(), (d["y"] > LIMIT).to_numpy()
        for rule, limit in (("Forecast above 300", LIMIT + 1e-9), ("Calibrated", t0)):
            fire = low & (d[m] >= limit).to_numpy()
            ep = caught = ar = false = 0
            lead = []
            for i in d.groupby("StationId").indices.values():
                E = runs(np.unique(np.r_[t[i][high[i]] + h, t[i][~low[i]]]))         # hours above 300, seen as target or origin
                f = np.sort(t[i][fire[i]])
                seen = t[i].min()
                for a, b in E:
                    if a - h < seen:
                        continue                                  # no forecast existed before it
                    ep += 1
                    w = f[(f >= a - h) & (f < a) & (f + h <= b)]
                    if len(w):
                        caught += 1
                        lead.append(a - w[0])
                hot = t[i][high[i]] + h
                for a, b in runs(f):
                    ar += 1
                    false += not np.isin(f[(f >= a) & (f <= b)] + h, hot).any()
            ev = low & high
            rows.append({"horizon": h, "period": period, "model": m, "rule": rule, "threshold": round(float(limit), 1), "calibration_events": len(c),
                         "detected": (fire & ev).sum() / ev.sum(), "precision": (fire & ev).sum() / fire.sum(), "alert_share": fire[low].mean(),
                         "episodes": ep, "episodes_caught": caught / ep, "median_warning_h": float(np.median(lead)), "alert_runs": ar, "false_runs": false / ar})
    return rows


def formula():
    """Which rules reproduce the published AQI? Official: NO2 and 8 h means. The file: NOx and 8 h maxima."""
    d = pd.read_csv("data/station_hour.csv", parse_dates=["Datetime"], usecols=["StationId", "Datetime", "AQI", "NOx", *BREAKS])
    err = {k: [] for k in ("official", "8 h maximum", "NOx in the NO2 table", "both")}
    for _, g in d.groupby("StationId"):
        g = g.set_index("Datetime").asfreq("h")
        for k in err:
            sub = {}
            for p, b in BREAKS.items():
                x = g["NOx" if p == "NO2" and k in ("NOx in the NO2 table", "both") else p]
                if p in ("CO", "O3"):
                    x = x.rolling(8, min_periods=1).max() if k in ("8 h maximum", "both") else x.rolling(8, min_periods=6).mean()
                else:
                    x = x.rolling(24, min_periods=16).mean()
                sub[p] = np.interp(x, b, LEVELS, left=np.nan)
            s = pd.DataFrame(sub, g.index)
            a = s.max(axis=1).where(s[["PM2.5", "PM10"]].notna().any(axis=1) & (s.notna().sum(axis=1) >= 3))
            err[k].append((a - g["AQI"].clip(upper=500)).abs().dropna())
    return {k: round(float(pd.concat(v).mean()), 2) for k, v in err.items()}


def recent_coverage(h):
    """Coverage by category at the origin in 2026, with a weekly bootstrap for the worst gap."""
    names = [f"{m}, {g}" for m in ("Frozen", "Retrained") for g in ("static", "adaptive")]
    p = pd.read_parquet(f"data/recent_pred_h{h}.parquet", columns=["Datetime", "y", "aqi", "live", *[f"{e}|{n}" for n in names for e in ("lo", "hi")]]).query("~live")
    cat = bucketize(p["aqi"].to_numpy(float))
    _, wk = np.unique(p["Datetime"].to_numpy().astype("datetime64[W]"), return_inverse=True)
    W = wk.max() + 1
    draw = np.random.default_rng(0).multinomial(W, np.full(W, 1 / W), 1000)
    n = np.bincount(wk * 6 + cat, minlength=W * 6).reshape(W, 6)
    rows = []
    for k in names:
        hit = ((p["y"] >= p[f"lo|{k}"]) & (p["y"] <= p[f"hi|{k}"])).to_numpy()
        c = np.bincount(wk * 6 + cat, hit, W * 6).reshape(W, 6)
        with np.errstate(invalid="ignore", divide="ignore"):
            b = np.nanmax(np.abs(draw @ c / (draw @ n) - .9), axis=1)
        rows.append({"horizon": h, "method": k, "worst_gap": np.abs(c.sum(0) / n.sum(0) - .9).max(), "low": np.percentile(b, 2.5), "high": np.percentile(b, 97.5),
                     **dict(zip(CATS, c.sum(0) / n.sum(0)))})
    return rows


if __name__ == "__main__":
    H = (1, 6, 24, 72)
    pd.DataFrame([r for h in H for r in recent_coverage(h)]).to_csv("results/recent_coverage_by_category.csv", index=False)
    pd.DataFrame([r for h in H for r in severity(h)]).to_csv("results/error_by_category.csv", index=False)
    pd.DataFrame([r for h in H for r in stations(h)]).to_csv("results/station_skill.csv", index=False)
    pd.DataFrame([capped(h) for h in H]).to_csv("results/capped_aqi.csv", index=False)
    pd.DataFrame([r for h in H[1:] for r in alerts(h)]).to_csv("results/alert_episodes.csv", index=False)
    json.dump(formula(), open("results/aqi_formula_variants.json", "w"), indent=1)
    for f in ("error_by_category", "station_skill", "capped_aqi", "alert_episodes", "recent_coverage_by_category"):
        print(f, "\n", pd.read_csv(f"results/{f}.csv").round(3).to_string())
