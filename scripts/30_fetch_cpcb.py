"""Download the public copy of CPCB's hourly archive and build the 2018-2024 table for the independent holdout.

Source: github.com/Vonter/india-cpcb-aqi (Open Database License; measurements by CPCB). About 1.2 GB.
"""
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from aqi.index import cpcb_aqi
from aqi.recent import GASES, LIMITS, base_features, drop_stuck

URL = "https://github.com/Vonter/india-cpcb-aqi/releases/latest/download/"
FILES = {"hourly.parquet": "cpcb-hourly-air-quality.parquet", "aqi_wide.parquet": "cpcb-aqi.parquet"}
OUT = Path("data/cpcb")
COLS = {"PM2.5 (µg/m³)": "PM2.5", "PM10 (µg/m³)": "PM10", "NO (µg/m³)": "NO", "NO2 (µg/m³)": "NO2", "SO2 (µg/m³)": "SO2", "Ozone (µg/m³)": "O3", "CO (mg/m³)": "CO"}
FROM, TO = pd.Timestamp("2017-12-24"), pd.Timestamp("2025-01-03")
STEP, H = 3, 24


def published(ids=None):
    """CPCB's published hourly station AQI, long format, Indian time."""
    w = pd.read_parquet(OUT / "aqi_wide.parquet", filters=None if ids is None else [("Station ID", "in", ids)])
    hours = [c for c in w if ":00" in c]
    a = w.melt(id_vars=["Station ID", "Date"], value_vars=hours, var_name="hour", value_name="pub").dropna()
    a["Datetime"] = a["Date"] + pd.to_timedelta(a["hour"])
    return a.rename(columns={"Station ID": "StationId"}).drop_duplicates(["StationId", "Datetime"])[["StationId", "Datetime", "pub"]]


def station_table(ids):
    d = pd.read_parquet(OUT / "hourly.parquet", columns=["Station ID", "Timestamp", *COLS], filters=[("Station ID", "in", ids)]).rename(columns=COLS)
    # labelled "UTC" but in Indian time, by the start of the hour; a reading is known at its end
    d["Datetime"] = pd.DatetimeIndex(d["Timestamp"]).tz_localize(None) + pd.Timedelta(hours=1)
    pub = published(ids)
    out = []
    for s, g in d.groupby("Station ID"):
        g = g.drop_duplicates("Datetime").set_index("Datetime").sort_index()[GASES].astype("float64")
        first = g.dropna(how="all").index.min()
        g = g[(g.index >= FROM) & (g.index < TO)]
        if g.notna().any(axis=1).sum() < 24 * 60:
            continue
        g = g.asfreq("h")
        g = pd.DataFrame({v: g[v].where(g[v].between(*LIMITS[v])) for v in GASES})
        f = base_features(pd.DataFrame({v: drop_stuck(g[v], live=True) for v in GASES}))          # inputs: only what was known
        y = cpcb_aqi(pd.DataFrame({v: drop_stuck(g[v]) for v in GASES}))                          # outcomes: full cleaning
        p = pub[pub["StationId"] == s].set_index("Datetime")["pub"].reindex(f.index)
        f["y"], f["y_pub"], f["pub"] = y.shift(-H), p.shift(-H), p
        f = f[(f.index.hour % STEP == 0) & f["aqi"].notna() & f["y"].notna()].astype("float32")
        out.append(f.assign(StationId=s, first=first).rename_axis("Datetime").reset_index())
    return pd.concat(out, ignore_index=True) if out else None


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, src in FILES.items():
        if not (OUT / name).exists():
            urllib.request.urlretrieve(URL + src, OUT / name)
    ids = sorted(set(pq.read_table(OUT / "hourly.parquet", columns=["Station ID"])["Station ID"].unique().to_pylist()))
    with ProcessPoolExecutor(3) as ex:
        t = pd.concat([x for x in ex.map(station_table, [ids[k:k + 12] for k in range(0, len(ids), 12)]) if x is not None], ignore_index=True)
    t = t[(t["Datetime"] >= "2018-01-01") & (t["Datetime"] < "2025-01-01")].sort_values(["Datetime", "StationId"], kind="stable").reset_index(drop=True)
    t.to_parquet("data/holdout.parquet", index=False)
    q = t["Datetime"].dt.year
    print(f"{len(t):,} rows, {t.StationId.nunique()} stations; published outcome present in {t.y_pub.notna().mean():.0%}")
    print(t.groupby(q).agg(rows=("y", "size"), stations=("StationId", "nunique")).T.to_string())
