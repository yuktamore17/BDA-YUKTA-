"""Checks of the CPCB archive that the third review asked for.

    python scripts/42_data_checks.py --part archive      # clock, target alignment, duplicates, 3-hour sampling
    python scripts/42_data_checks.py --part definition   # published against computed AQI
    python scripts/42_data_checks.py --part radius       # neighbourhoods of 100 to 500 km for the 2026 classifier
"""
import argparse
import importlib
import json

import numpy as np
import pandas as pd

from aqi.config import SEED
from aqi.index import cpcb_aqi
from aqi.recent import GASES, LIMITS, geometry

F = importlib.import_module("30_fetch_cpcb")


def runs(x, gap):
    """Number of runs above 300 and how many last under 3 h. `x`: hourly or thinned series of one station; `gap`: hours between rows."""
    e = (x > 300).to_numpy()
    k = np.flatnonzero(np.diff(np.r_[False, e, False].astype(int)))
    length = (k[1::2] - k[::2]) * gap
    return len(length), int((length < 3).sum()) if gap == 1 else 0


def archive(every=12):
    out = {}
    t = pd.read_parquet("data/holdout.parquet", columns=["StationId", "Datetime", "aqi", "y"])
    k = t.set_index(["StationId", "Datetime"])["aqi"]
    later = k.reindex(pd.MultiIndex.from_arrays([t["StationId"], t["Datetime"] + pd.Timedelta(hours=24)])).to_numpy()
    ok = np.isfinite(later)
    bad = ok & (np.abs(later - t["y"].to_numpy()) >= .01)
    out["alignment"] = {"rows": len(t), "duplicate station-hours": int(k.index.duplicated().sum()), "with the later hour in the table": int(ok.sum()), "differ": int(bad.sum()), "differ, test quarters": int((bad & (t["Datetime"] >= "2020-07-01").to_numpy()).sum()), "stations": int(t.loc[bad, "StationId"].nunique()), "on different sides of 300": int(((later > 300) != (t["y"] > 300))[bad].sum())}
    # every such row must equal the fully cleaned AQI exactly 24 h later: the difference is the cleaning, not the clock
    equal, m = 0, t[bad]
    ids = m["StationId"].unique().tolist()
    for a in range(0, len(ids), 30):
        d = pd.read_parquet(F.OUT / "hourly.parquet", columns=["Station ID", "Timestamp", *F.COLS], filters=[("Station ID", "in", ids[a:a + 30])]).rename(columns=F.COLS)
        d["Datetime"] = pd.DatetimeIndex(d["Timestamp"]).tz_localize(None) + pd.Timedelta(hours=1)
        for s, g in d.groupby("Station ID"):
            g = g.drop_duplicates("Datetime").set_index("Datetime").sort_index()[GASES].astype("float64")
            g = g[(g.index >= F.FROM) & (g.index < F.TO)].asfreq("h")
            full = cpcb_aqi(pd.DataFrame({v: F.drop_stuck(g[v].where(g[v].between(*LIMITS[v]))) for v in GASES}))
            q = m[m["StationId"] == s]
            equal += int((np.abs(full.reindex(q["Datetime"] + pd.Timedelta(hours=24)).to_numpy() - q["y"].to_numpy()) < .01).sum())
    out["alignment"]["equal to the fully cleaned AQI 24 h later"] = equal
    # clock: the published AQI should fit the AQI from readings best at zero shift
    ids = sorted(t["StationId"].unique())[::every]
    d = pd.read_parquet(F.OUT / "hourly.parquet", columns=["Station ID", "Timestamp", *F.COLS], filters=[("Station ID", "in", ids), ("Timestamp", ">=", pd.Timestamp("2023-01-01", tz="UTC")), ("Timestamp", "<", pd.Timestamp("2025-01-01", tz="UTC"))]).rename(columns=F.COLS)
    d["Datetime"] = pd.DatetimeIndex(d["Timestamp"]).tz_localize(None) + pd.Timedelta(hours=1)
    out["duplicate rows in the archive sample"] = int(d.duplicated(["Station ID", "Datetime"]).sum())
    pub, shift, thin = F.published(ids), {k: [] for k in range(-6, 7)}, np.zeros(5, int)
    share = [[], []]
    for s, g in d.groupby("Station ID"):
        g = g.drop_duplicates("Datetime").set_index("Datetime").sort_index()[GASES].astype("float64").asfreq("h")
        c = cpcb_aqi(g, "index")
        p = pub[pub["StationId"] == s].set_index("Datetime")["pub"].reindex(c.index)
        for k in shift:
            shift[k].append((c - p.shift(-k)).abs().dropna())
        n, short = runs(p, 1)
        z = p[p.index.hour % 3 == 0]
        thin += [n, short, runs(z, 3)[0], int((p > 300).sum()), int((z > 300).sum())]
        share[0].append(p.dropna() > 300)
        share[1].append(z.dropna() > 300)
    out["clock"] = {"MAE by shift of the published value (hours)": {str(k): round(float(pd.concat(v).mean()), 2) for k, v in shift.items()}, "stations": len(ids)}
    out["three-hour sampling"] = {"runs above 300, every hour": int(thin[0]), "of these shorter than 3 h": int(thin[1]), "runs above 300, every third hour": int(thin[2]), "share of hours above 300, every hour": float(pd.concat(share[0]).mean()), "share, every third hour": float(pd.concat(share[1]).mean())}
    json.dump(out, open("results/archive_checks.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


def definition():
    """Published against computed AQI on the same station-hours, 2018 to November 2026."""
    M = importlib.import_module("24_aqi_checks")
    t = pd.concat([pd.read_parquet(f"data/published_{k}.parquet", columns=["StationId", "Datetime", "pub", "aqi"]) for k in ("dev", "final")]).dropna().rename(columns={"aqi": "calc"})
    out = M.compare(t, "results/aqi_agreement_matrix_all.csv")
    out["stations"], out["above 300, computed over published"] = int(t["StationId"].nunique()), float((t["calc"] > 300).sum() / (t["pub"] > 300).sum())
    y = t["Datetime"].dt.year
    out["computed over published, by year"] = {int(k): round(float((g["calc"] > 300).sum() / (g["pub"] > 300).sum()), 2) for k, g in t.groupby(y)}
    json.dump(out, open("results/definition_all.json", "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


def radius(h=24):
    M = importlib.import_module("19_severe")
    from aqi.severe import calibrate, gfs_windows, region_shares, week_bootstrap
    from aqi.recent import recent_masks
    f, X, y, _ = importlib.import_module("12_recent_forecast").load("data/era_recent.parquet", h)
    meta, st = f[["StationId", "Datetime"]], json.load(open("data/recent_stations.json"))
    ids = np.sort(meta["StationId"].unique())
    dist = geometry(*(np.array([st[str(i)][k] for i in ids]) for k in ("lat", "lon")))[0]
    I = {k: np.flatnonzero(v & np.isfinite(y)) for k, v in recent_masks(f["Datetime"], h).items()}
    e, now, base = (y > 300).astype(float), X["aqi"].to_numpy("float64"), pd.concat([X, gfs_windows(meta, h)], axis=1)
    rows, sq = [], {}
    for km in (300, 100, 200, 500):
        R = pd.concat([base, region_shares(meta, now, dist < km)], axis=1)
        m = M.classifier(R.iloc[I["train"]], e[I["train"]], R.iloc[I["gate"]], e[I["gate"]], SEED)
        s = {k: m.predict(R.iloc[I[k]], raw_score=True) for k in ("calib", "test")}
        own = 1 / (1 + np.exp(-s["test"]))
        sq[km] = (own - e[I["test"]]) ** 2
        x = week_bootstrap(meta["Datetime"].to_numpy()[I["test"]], sq[km] - sq[300])
        rows.append({"radius_km": km, "median neighbours": float(np.median((dist < km).sum(1) - 1)), "brier": sq[km].mean(), "brier fixed map": np.mean((calibrate(s["calib"], e[I["calib"]]).predict(s["test"]) - e[I["test"]]) ** 2), "diff": x[0], "low95": x[1], "high95": x[2]})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).sort_values("radius_km").to_csv("results/radius_sensitivity.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("archive", "definition", "radius"), required=True)
    {"archive": archive, "definition": definition, "radius": radius}[ap.parse_args().part]()
