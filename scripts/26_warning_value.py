"""Robust uncertainty for the main comparisons, and what the warnings are worth, at 24 h.

    python scripts/26_warning_value.py --period 2019|2026|winter
"""
import argparse
import importlib
from math import erfc, sqrt

import numpy as np
import pandas as pd

from aqi.severe import calibrate

F = importlib.import_module("21_severe_followup")
runs = importlib.import_module("17_diagnostics").runs
OLD, OLDP = "Risk model 2015-18", "Point forecast 2015-18"
HYB, SEV, REG, GFS = F.REF, "Exceedance model", "+ regional inputs", "+ weather forecasts"
H = 24
RATIOS = (.02, .05, .1, .2, .3, .5, .7)


def tables(period):
    if period == "winter":
        d = pd.read_parquet("data/winter_h24.parquet")
    else:
        d = F.load(int(period), H)
        t = pd.read_parquet(f"data/tuned_{period}.parquet").rename(columns=lambda c: c.replace("risk|", "Tuned ") + "|0" if c.startswith("risk") else c)
        t["StationId"] = t["StationId"].astype(str)
        d = d.merge(t[[c for c in t if c.startswith("Tuned") or c in F.KEY]], on=F.KEY, how="left")
    d["StationId"] = d["StationId"].astype(str)
    if period == "2026":
        o = pd.read_parquet("data/old_on_2026_h24.parquet")
        d = d.merge(o.assign(StationId=o["StationId"].astype(str)), on=F.KEY, how="left")
    return d


def cells(week, station, v):
    """Sums of v per week and station."""
    return np.bincount(week * (station.max() + 1) + station, v, (week.max() + 1) * (station.max() + 1)).reshape(week.max() + 1, -1)


def spread(week, station, v, block=1, by="week", n=2000, seed=0):
    """95% interval of the mean of v from resampling blocks of weeks, stations, or both."""
    rng = np.random.default_rng(seed)
    A, C = cells(week // block, station, v), cells(week // block, station, np.ones(len(v)))
    w = rng.multinomial(len(A), np.full(len(A), 1 / len(A)), n) if by != "station" else np.ones((n, len(A)))
    s = rng.multinomial(A.shape[1], np.full(A.shape[1], 1 / A.shape[1]), n) if by != "week" else np.ones((n, A.shape[1]))
    b = ((w @ A) * s).sum(1) / ((w @ C) * s).sum(1)
    return *np.percentile(b, [2.5, 97.5]), b.std()


def holm(p):
    o, out, top = np.argsort(p), np.empty(len(p)), 0
    for i, k in enumerate(o):
        top = max(top, min(1, p[k] * (len(p) - i)))
        out[k] = top
    return out


def points(period, d):
    """MAE of the tuned point forecasts and of simple references on the same rows."""
    te = d[d["part"] == "test"]
    x = pd.read_parquet(f"data/tuned_{period}.parquet")
    x["StationId"] = x["StationId"].astype(str)
    x = te[F.KEY].merge(x, on=F.KEY, how="left")
    a = pd.read_parquet("data/features.parquet" if period == "2019" else "data/era_recent_all.parquet", columns=[*F.KEY, "aqi"])
    a = a.assign(StationId=a["StationId"].astype(str), Datetime=a["Datetime"] + pd.Timedelta(hours=168 - H)).rename(columns={"aqi": "week"})
    x = x.merge(a, on=F.KEY, how="left")
    y = x["y"].to_numpy(float)
    r = {"Persistence": x["aqi"], "Same hour, one week before": x["week"], **{c.split("|")[1] + ", tuned": x[c] for c in x if c.startswith("point|")}}
    hyb = [te[c].to_numpy(float) for c in te if c.startswith(HYB + "|")]
    ok = x["week"].notna().to_numpy()
    out = [{"model": k, "MAE": np.abs(v - y).mean(), "MAE_common": np.abs(v - y)[ok].mean()} for k, v in r.items()]
    out.append({"model": "Hybrid", "MAE": np.mean([np.abs(v - y).mean() for v in hyb]), "MAE_common": np.mean([np.abs(v - y)[ok].mean() for v in hyb])})
    pd.DataFrame(out).assign(period=period, share_common=ok.mean()).to_csv(f"results/tuned_point_{period}.csv", index=False)
    print(pd.DataFrame(out).round(2).to_string())


def main(period):
    d = tables(period)
    if period != "winter":
        points(period, d)
    part, t, y = d["part"].to_numpy(), d["Datetime"].to_numpy(), d["y"].to_numpy(float)
    te, e = part == "test", (y > 300).astype(float)
    et, now = e[te], d["aqi"].to_numpy(float)[te]
    hour = t[te].astype("datetime64[h]").astype(int)
    week, sta = (hour - hour.min()) // 168, np.unique(d["StationId"].to_numpy()[te], return_inverse=True)[1]
    seeds = lambda m: [d[c].to_numpy(float) for c in d if c.split("|")[0] == m]
    own = lambda s: 1 / (1 + np.exp(-s[te]))
    fixed = lambda s: calibrate(s[~te], e[~te]).predict(s[te])
    roll = lambda s: F.rolling(s, e, t, part, H)[te]
    prob = lambda m, fn: [fn(s) for s in seeds(m)]
    P = {(HYB, "rolling"): prob(HYB, roll), (HYB, "fixed"): prob(HYB, fixed)}
    for m in (SEV, REG, GFS):
        if seeds(m):
            P[m, "own"], P[m, "fixed"], P[m, "rolling"] = prob(m, own), prob(m, fixed), prob(m, roll)
    if seeds(OLD):
        P[OLDP, "rolling"], P[OLD, "own"], P[OLD, "rolling"] = prob(OLDP, roll), prob(OLD, own), prob(OLD, roll)
    tuned = [c.split("|")[0] for c in d if c.startswith("Tuned")]
    for m in tuned:
        P[m, "own"] = prob(m, own)
    sq = {k: np.mean([(p - et) ** 2 for p in v], 0) for k, v in P.items()}

    # ---- uncertainty
    rows = []
    for k in sq:
        ref = (HYB, "fixed") if k[1] == "fixed" else (HYB, "rolling")
        if k[0] == HYB:
            rows.append({"model": k[0], "map": k[1], "brier": sq[k].mean()})
            continue
        v = sq[k] - sq[ref]
        r = {"model": k[0], "map": k[1], "brier": sq[k].mean(), "diff": v.mean()}
        for tag, kw in (("1 week", {}), ("2 weeks", {"block": 2}), ("4 weeks", {"block": 4}), ("stations", {"by": "station"}), ("weeks and stations", {"by": "both"})):
            r[f"{tag} low"], r[f"{tag} high"], sd = spread(week, sta, v, **kw)
            if tag == "1 week":
                r["p"] = erfc(abs(v.mean()) / sd / sqrt(2))
        rows.append(r)
    R = pd.DataFrame(rows)
    i = (R["map"] == "fixed") & R["p"].notna()
    R.loc[i, "p_holm"] = holm(R.loc[i, "p"].to_numpy())
    if period != "2019":                                       # only stations whose gas readings are confirmed as ug/m3
        fit = pd.read_csv("results/unit_check_stations.csv", index_col=0)
        good = np.isin(d["StationId"].to_numpy()[te].astype(int), fit.index[(fit["labelled ppb"] == "mass") & (fit["labelled ug/m3"] != "sum")])
        for i, (m, k) in enumerate(zip(R["model"], R["map"])):
            R.loc[i, "diff confirmed units"] = (sq[m, k] - sq[HYB, "fixed" if k == "fixed" else "rolling"])[good].mean()
    if seeds(OLD):
        v = sq[OLD, "own"] - sq[OLDP, "rolling"]
        print("2015-18: classifier minus point forecast", v.mean(), spread(week, sta, v)[:2], spread(week, sta, v, by="both")[:2])
    R.assign(period=period).to_csv(f"results/uncertainty_{period}.csv", index=False)
    print(R.round(5).to_string())

    # ---- warnings, for hours at or below 300 when the forecast is made
    low = now <= 300
    n_events, sw = int(et[low].sum()), len(np.unique(sta[low].astype(np.int64) * 1000 + week[low]))
    W = np.random.default_rng(0).multinomial(week.max() + 1, np.full(week.max() + 1, 1 / (week.max() + 1)), 1000)
    out, curve, value = [], [], []
    for name in ((HYB, "rolling"), (GFS if seeds(GFS) else REG, "rolling"), *([(OLD, "own")] if seeds(OLD) else [])):
        for s, p in enumerate(P[name]):
            # precision and recall over all thresholds
            o = np.argsort(-p[low], kind="stable")
            tp = np.cumsum(et[low][o])
            k = np.unique(np.linspace(0, len(tp) - 1, 4000).astype(int))
            curve.append(pd.DataFrame({"model": name[0], "seed": s, "recall": tp[k] / n_events, "precision": tp[k] / (k + 1)}))
            for rule, budget in (("as many alerts as events", n_events), ("twice as many alerts as events", 2 * n_events), ("four times as many", 4 * n_events)):
                f = np.zeros(len(p), bool)
                f[np.flatnonzero(low)[o[:budget]]] = True
                a = {x: np.bincount(week, q, week.max() + 1) for x, q in (("tp", f & (et == 1)), ("f", f), ("e", low & (et == 1)))}
                det, pre = (W @ a["tp"]) / (W @ a["e"]), (W @ a["tp"]) / np.maximum(W @ a["f"], 1)
                caught = ep = alarms = false = 0
                dur, lead = [], []
                for j in range(sta.max() + 1):
                    m = sta == j
                    E = runs(np.unique(np.r_[hour[m & (et == 1)] + H, hour[m & ~low]]))
                    A = np.sort(hour[m & f])
                    for x, z in E:
                        if x - H < hour[m].min():
                            continue
                        ep += 1
                        hit = A[(A < x) & (A + H >= x) & (A + H <= z)]
                        caught += len(hit) > 0
                        if len(hit):
                            lead.append(x - hit[0])
                    hot = hour[m & (et == 1)]
                    for x, z in runs(A):
                        alarms += 1
                        dur.append(z - x + 1)
                        false += not np.isin(np.arange(x, z + 1), hot).any()
                out.append({"model": name[0], "rule": rule, "threshold": p[f].min(), "detected": a["tp"].sum() / n_events, "precision": a["tp"].sum() / f.sum(), "det_low": np.percentile(det, 2.5), "det_high": np.percentile(det, 97.5),
                            "pre_low": np.percentile(pre, 2.5), "pre_high": np.percentile(pre, 97.5), "episodes": ep, "episodes_caught": caught / ep, "false_alert_hours_per_station_week": (f & (et == 0)).sum() / sw,
                            "false_runs_per_station_week": false / sw, "false_run_share": false / alarms, "median_run_hours": np.median(dur), "median_lead_hours": np.median(lead)})
            # value relative to always or never acting, for a cost / loss ratio c (Richardson 2000)
            q, z = p[low], et[low]
            for c in RATIOS:
                cost = c * (q > c).mean() + (z * (q <= c)).mean()
                clim, perfect = min(c, z.mean()), c * z.mean()
                value.append({"model": name[0], "cost_loss": c, "value": (clim - cost) / (clim - perfect)})
    A = pd.DataFrame(out).groupby(["rule", "model"], sort=False).mean().reset_index().assign(period=period, events=n_events, hours=int(low.sum()))
    A.to_csv(f"results/warnings_{period}.csv", index=False)
    pd.DataFrame(value).groupby(["cost_loss", "model"]).mean().reset_index().assign(period=period).to_csv(f"results/value_{period}.csv", index=False)
    c = pd.concat(curve)
    grid = np.linspace(.01, .99, 99)
    pd.concat([pd.DataFrame({"model": m, "recall": grid, "precision": np.mean([np.interp(grid, x["recall"], x["precision"]) for _, x in g.groupby("seed")], 0)}) for m, g in c.groupby("model")]).to_csv(f"results/precision_recall_{period}.csv", index=False)
    print(A.round(3).T.to_string())
    print(pd.read_csv(f"results/value_{period}.csv").pivot(index="cost_loss", columns="model", values="value").round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", choices=("2019", "2026", "winter"), required=True)
    main(ap.parse_args().period)
