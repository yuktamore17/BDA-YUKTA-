"""Build matching feature tables for the old (2015-H1 2019) and recent (2025-2026) data."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from aqi.config import SEED, TEST_START
from aqi.index import cpcb_aqi
from aqi.recent import (GASES, NAMES, TRAIN_END, base_features, drop_stuck, load_clean, spatial_features, targets)


def old_table():
    d = pd.read_csv("data/station_hour.csv", parse_dates=["Datetime"], usecols=["StationId", "Datetime", "AQI", *GASES])
    parts, check = [], []
    for s, g in d.groupby("StationId"):
        g = g.set_index("Datetime").asfreq("h")
        f = base_features(g)
        check.append(pd.DataFrame({"pub": g["AQI"], "calc": f["aqi"]}).dropna())
        parts.append(pd.concat([f, targets(f["aqi"])], axis=1).assign(StationId=s))
    c = pd.concat(check)
    c["pub"] = c["pub"].clip(upper=500)
    diff = (c["calc"] - c["pub"]).abs()
    json.dump({"hours": len(c), "correlation": round(float(c.corr().iloc[0, 1]), 4), "median_abs_diff": round(float(diff.median()), 2),
               "mean_abs_diff": round(float(diff.mean()), 2)}, open("results/aqi_formula_check.json", "w"), indent=1)
    t = pd.concat(parts).rename_axis("Datetime").reset_index()
    return t[t["aqi"].notna() & (t["Datetime"] < TEST_START)]


def recent_table():
    meta = json.loads(Path("data/recent_stations.json").read_text())
    w = load_clean("data/recent_hourly.parquet", [int(i) for i in meta])
    hours = pd.date_range(w.index.levels[1].min(), w.index.levels[1].max(), freq="h")
    base, true, T = {}, {}, {v: {} for v in [*NAMES.values(), "aqi"]}
    for s, g in w.groupby(level=0):
        g = g.droplevel(0).reindex(hours)
        # outcomes use the full cleaning; inputs blank a stuck sensor only once it could be known to be stuck
        true[s] = cpcb_aqi(pd.DataFrame({v: drop_stuck(g[v]) for v in GASES}))
        if true[s].notna().sum() < 24 * 180:              # need half a year of valid AQI
            continue
        for v in GASES:
            g[v] = drop_stuck(g[v], live=True)
        base[s] = base_features(g)
        for v in NAMES.values():
            T[v][s] = g[v]
        T["aqi"][s] = base[s]["aqi"]
    T = {k: pd.DataFrame(v) for k, v in T.items()}
    ids = list(base)
    F = spatial_features(T, [meta[str(s)]["lat"] for s in ids], [meta[str(s)]["lon"] for s in ids])
    parts = []
    for s in ids:
        x = pd.concat([base[s], pd.DataFrame({k: v[s] for k, v in F.items()}), targets(true[s]), true[s].rename("aqi_full")], axis=1)
        parts.append(x.assign(StationId=str(s), Agency=meta[str(s)]["name"].rsplit(" - ", 1)[-1]))
    t = pd.concat(parts).rename_axis("Datetime").reset_index()
    return t[t["aqi"].notna() | t["aqi_full"].notna()].reset_index(drop=True)


def save(t, path):
    num = t.select_dtypes("float").columns
    t[num] = t[num].astype("float32")
    t.reset_index(drop=True).to_parquet(path)
    print(path, f"{len(t):,} rows, {t.StationId.nunique()} stations, mean AQI {t.aqi.mean():.0f}")


if __name__ == "__main__":
    save(old_table(), "data/era_old.parquet")
    r = recent_table()
    # half of the training hours, chosen at random, matches the size of the old training set
    # (drawn first for hours with a fully cleaned AQI, so that the sample is the one used before inputs were cleaned causally)
    known, rng = r["aqi_full"].notna().to_numpy(), np.random.default_rng(SEED)
    draw = np.empty(len(r))
    draw[known], draw[~known] = rng.random(known.sum()), rng.random((~known).sum())
    r = r[r["aqi"].notna()]
    keep = (r["Datetime"] >= TRAIN_END) | (draw[r.index] < 0.5)
    save(r[keep], "data/era_recent.parquet")
    r[["StationId", "Datetime", "aqi"]].to_parquet("data/era_recent_all.parquet")      # every hour, for the website
    q = r.groupby(["StationId"])["aqi"].count()
    m = r.assign(month=r["Datetime"].dt.strftime("%Y-%m")).groupby("month")["aqi"].agg(["mean", "median", "count"])
    m.round(1).to_csv("results/recent_monthly_aqi.csv")
    print(m.round(0).T.to_string(), "\nhours per station", q.describe().round(0).to_dict())
