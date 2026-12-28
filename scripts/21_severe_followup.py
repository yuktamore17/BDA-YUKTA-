"""Follow-up of PROTOCOL.md: rolling recalibration, deep baselines, and where the errors come from.

Reads data/severe_raw_*.parquet (script 19) and data/deep_*.parquet (script 20).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from aqi.index import BREAKS, LEVELS
from aqi.severe import LIMIT, calibrate, event_scores, week_bootstrap

WEEKS = 8
REF = "Current hybrid forecast"
NO_PROBABILITY = (REF, "Current AQI only")
PLAIN = ["PB", "CH", "HR", "DL", "UP", "BR", "WB"]                       # Indo-Gangetic Plain, older file
KEY = ["StationId", "Datetime"]


def load(period, h):
    d = pd.read_parquet(f"data/severe_raw_{period}_h{h}.parquet")
    d["StationId"] = d["StationId"].astype(str)
    for name, label in (("patch", "Patch transformer"), ("graph", "Graph transformer"), ("linear", "DLinear"), ("tcn", "TCN")):
        for s in range(3):
            f = Path(f"data/deep_{period}_{name}_s{s}.parquet")
            if f.exists():
                x = pd.read_parquet(f, filters=[("horizon", "==", h)], columns=[*KEY, "logit", "point"])
                x["StationId"] = x["StationId"].astype(str)
                d = d.merge(x.rename(columns={"logit": f"{label}|{s}", "point": f"point {label}|{s}"}), on=KEY, how="left")
    return d


def rolling(score, event, t, part, h):
    """Probability for each test row from a map refitted weekly on the last WEEKS weeks of arrived outcomes."""
    hour = t.astype("datetime64[h]").astype("int64")
    test = part == "test"
    start = hour[test].min()
    out = np.full(len(score), np.nan)
    span = WEEKS * 168
    cal = ~test
    for a in range(start, hour[test].max() + 1, 168):
        i = test & (hour >= a) & (hour < a + 168)
        fit = test & (hour + h <= a) & (hour + h > a - span)
        if a - start < span:
            fit |= cal
        if i.any():
            out[i] = calibrate(score[fit], event[fit]).predict(score[i])
    return out


def groups(period, h, te):
    """Season, region, main pollutant and mixing height for each test row."""
    g = pd.DataFrame(index=te.index)
    m = te["Datetime"].dt.month
    g["Season"] = np.select([m.isin([12, 1, 2]), m.isin([3, 4, 5]), m.isin([6, 7, 8, 9])], ["Winter (Dec-Feb)", "Spring (Mar-May)", "Monsoon (Jun-Sep)"], "Post-monsoon (Oct-Nov)")
    if period == 2019:
        plain = te["StationId"].str[:2].isin(PLAIN)
        src = "data/features.parquet"
    else:
        st = json.load(open("data/recent_stations.json"))
        ok = {k: (v["lat"] > 24 and v["lat"] < 32.5 and 74 < v["lon"] < 88.5 and not v["name"].endswith(("RSPCB", "MPPCB"))) or v["name"].endswith("WBPCB") for k, v in st.items()}
        plain = te["StationId"].map(ok)
        src = "data/era_recent.parquet"
    g["Region"] = np.where(plain, "Indo-Gangetic Plain", "Elsewhere")
    f = pd.read_parquet(src, columns=[*KEY, "PM2.5_mean24", "PM10_mean24"])
    f["StationId"] = f["StationId"].astype(str)
    f = te[[*KEY, "aqi"]].merge(f, on=KEY, how="left")
    sub = {p: np.interp(f[f"{p}_mean24"], BREAKS[p], LEVELS) for p in ("PM2.5", "PM10")}
    top = np.fmax(sub["PM2.5"], sub["PM10"])
    g["Main pollutant"] = np.select([(sub["PM2.5"] == top) & (top >= f["aqi"] - 15), (sub["PM10"] == top) & (top >= f["aqi"] - 15)], ["PM2.5", "PM10"], "Gas or unclear")
    if "hpbl" in te:
        q = te["hpbl"].quantile([1 / 3, 2 / 3])
        g["Forecast mixing height"] = np.select([te["hpbl"].isna(), te["hpbl"] < q.iloc[0], te["hpbl"] < q.iloc[1]], ["Missing", f"Low (below {q.iloc[0]:.0f} m)", "Middle"], f"High (above {q.iloc[1]:.0f} m)")
    return g


def main(period, h):
    d = load(period, h)
    part, t = d["part"].to_numpy(), d["Datetime"].to_numpy()
    event = (d["y"].to_numpy() > LIMIT).astype(float)
    te = part == "test"
    et, low, days = event[te], d["aqi"].to_numpy()[te] <= LIMIT, t[te]
    names = {}
    for c in d.columns:
        if "|" in c and not c.startswith("point"):
            names.setdefault(c.split("|")[0], []).append(c)
    a, b = d[f"{REF}|0"].to_numpy(float)[~te], d[f"{REF}|0"].to_numpy(float)[te]
    k = np.sort(a[(d["aqi"].to_numpy()[~te] <= LIMIT) & (event[~te] == 1)])
    budget = int((b[low] >= k[max(int(np.floor(.2 * (len(k) + 1))) - 1, 0)]).sum())
    rows, sq, prob, dy = [], {}, {}, d["y"].to_numpy()[te]
    for name, cols in names.items():
        miss = d.loc[te, cols].isna().to_numpy().mean()
        assert miss == 0, (name, miss)
        for how in ("fixed map", "rolling map", "own probability"):
            if how == "own probability" and name in NO_PROBABILITY:
                continue
            r, q, pr = [], [], []
            for c in cols:
                s = d[c].to_numpy(float)
                ok = np.isfinite(s)
                if how == "fixed map":
                    p = calibrate(s[ok & ~te], event[ok & ~te]).predict(s[te])
                elif how == "rolling map":
                    p = rolling(s[ok], event[ok], t[ok], part[ok], h)[te[ok]]
                else:
                    p = 1 / (1 + np.exp(-s[te]))
                r.append(event_scores(s[te], p, et, low, budget))
                q.append((p - et) ** 2)
                pr.append(p)
            sq[name, how], prob[name, how] = np.mean(q, 0), np.mean(pr, 0)
            m = {"MAE": np.mean([np.abs(d.loc[te, f"point {c}"] - dy).mean() for c in cols])} if f"point {cols[0]}" in d else {}
            rows.append({"model": name, "map": how, "seeds": len(cols), **pd.DataFrame(r).mean().to_dict(), **m})
    R = pd.DataFrame(rows).set_index(["model", "map"])
    for k in sq:
        R.loc[k, ["diff", "low95", "high95"]] = week_bootstrap(days, sq[k] - sq[REF, "fixed map" if k[1] == "fixed map" else "rolling map"])
        R.loc[k, ["roll", "roll_low95", "roll_high95"]] = week_bootstrap(days, sq[k] - sq[k[0], "fixed map"])
    R.reset_index().assign(period=period, horizon=h, budget=budget).to_csv(f"results/severe_followup_{period}_h{h}.csv", index=False)
    print(period, h, "\n", R[["seeds", "brier", "diff", "low95", "high95", "roll", "roll_low95", "roll_high95", "ap", "ap_low", "detected_at_budget", "mean_prob", "event_rate"] + (["MAE"] if "MAE" in R else [])].round(4).to_string())

    # where the errors come from, with the rolling map
    G = groups(period, h, d[te].reset_index(drop=True))
    out = []
    for col in G:
        for v in np.unique(G[col]):
            i = (G[col] == v).to_numpy()
            base = et[i].mean()
            for name in names:
                b = sq[name, "rolling map"][i].mean()
                out.append({"split": col, "group": v, "model": name, "rows": int(i.sum()), "event_rate": base, "mean_prob": prob[name, "rolling map"][i].mean(),
                            "brier": b, "skill_vs_base_rate": 1 - b / (base * (1 - base)) if base > 0 else np.nan})
    pd.DataFrame(out).to_csv(f"results/severe_groups_{period}_h{h}.csv", index=False)
    # reliability curve
    rel = []
    for (name, how), p in prob.items():
        c = np.clip((p * 10).astype(int), 0, 9)
        for j in range(10):
            if (c == j).sum() >= 200:
                rel.append({"model": name, "map": how, "bin": j, "forecast": p[c == j].mean(), "observed": et[c == j].mean(), "rows": int((c == j).sum())})
    pd.DataFrame(rel).to_csv(f"results/severe_reliability_{period}_h{h}.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", type=int, choices=(2019, 2026), required=True)
    ap.add_argument("--horizon", type=int, required=True)
    a = ap.parse_args()
    main(a.period, a.horizon)
