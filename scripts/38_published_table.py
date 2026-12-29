"""Tables for the models trained on CPCB's published AQI: development data (2018-2024) and the sealed final test (2025-2026).

Inputs as in 30_fetch_cpcb.py plus the published AQI and its history up to the forecast time. Outcomes 6, 24 and 72 h ahead:
y* is the AQI computed by the written rule, p* the value CPCB published. The final test holds only station-hours that no model
of this project has been trained or scored on: every station from 1 January to 18 February 2025, and afterwards the
stations that are not among the 215 of the 2025-2026 data.
"""
import importlib
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from aqi.index import cpcb_aqi
from aqi.recent import GASES, LIMITS, base_features, clean, drop_stuck

F = importlib.import_module("30_fetch_cpcb")
FROM, SPLIT, SEEN, STEP, HS = pd.Timestamp("2017-12-24"), pd.Timestamp("2025-01-01"), pd.Timestamp("2025-02-19"), 3, (6, 24, 72)
PUB_LAGS = (3, 6, 24, 48, 72, 168)


def station_table(ids):
    d = pd.read_parquet(F.OUT / "hourly.parquet", columns=["Station ID", "State", "City", "Timestamp", *F.COLS], filters=[("Station ID", "in", ids)]).rename(columns=F.COLS)
    d["Datetime"] = pd.DatetimeIndex(d["Timestamp"]).tz_localize(None) + pd.Timedelta(hours=1)
    pub, out = F.published(ids), []
    for s, g in d.groupby("Station ID"):
        state, city = g["State"].iloc[0], g["City"].iloc[0]
        g = g.drop_duplicates("Datetime").set_index("Datetime").sort_index()[GASES].astype("float64")
        first = g.dropna(how="all").index.min()
        g = g[g.index >= FROM]
        if g.notna().any(axis=1).sum() < 24 * 60:
            continue
        g = g.asfreq("h")
        g = pd.DataFrame({v: g[v].where(g[v].between(*LIMITS[v])) for v in GASES})
        f = base_features(pd.DataFrame({v: drop_stuck(g[v], live=True) for v in GASES}))
        y = cpcb_aqi(pd.DataFrame({v: drop_stuck(g[v]) for v in GASES}))
        p = pub[pub["StationId"] == s].set_index("Datetime")["pub"].reindex(f.index)
        f["pub"] = p
        for k in PUB_LAGS:
            f[f"pub_lag{k}"] = p.shift(k)
        for w in (24, 72):
            f[f"pub_mean{w}"] = p.rolling(w, min_periods=w // 3).mean()
        f["pub_max24"] = p.rolling(24, min_periods=8).max()
        for h in HS:
            f[f"y{h}"], f[f"p{h}"] = y.shift(-h), p.shift(-h)
        f = f[(f.index.hour % STEP == 0) & f["aqi"].notna() & (f["y24"].notna() | f["p24"].notna()) & (f.index >= "2018-01-01")].astype("float32")
        out.append(f.assign(StationId=s, State=state, City=city, first=first).rename_axis("Datetime").reset_index())
    return pd.concat(out, ignore_index=True) if out else None


def used_ids(a=pd.Timestamp("2025-11-01"), b=pd.Timestamp("2026-02-01")):
    """Archive ids of the stations in the 2025-2026 data, by name and by their readings.

    Names alone miss stations that OpenAQ and CPCB spell differently, so each OpenAQ station is also paired with the
    archive station that most often reports the same particulate value in the same hour of one winter.
    """
    by_name = importlib.import_module("24_aqi_checks").names()
    r = clean(pd.read_parquet("data/recent_hourly.parquet", filters=[("Datetime", ">=", a), ("Datetime", "<", b), ("parameter", "in", ["pm25", "pm10"])]))
    cols = {"PM2.5": "PM2.5 (µg/m³)", "PM10": "PM10 (µg/m³)"}
    d = pd.read_parquet(F.OUT / "hourly.parquet", columns=["Station ID", "Timestamp", *cols.values()], filters=[("Timestamp", ">=", a.tz_localize("UTC") - pd.Timedelta(hours=1)), ("Timestamp", "<", b.tz_localize("UTC"))])
    d["Datetime"] = pd.DatetimeIndex(d["Timestamp"]).tz_localize(None) + pd.Timedelta(hours=1)
    d, best = d.drop_duplicates(["Station ID", "Datetime"]), {}
    for v, c in cols.items():
        ours = r[v].unstack(0)
        A = d.pivot(index="Datetime", columns="Station ID", values=c).reindex(ours.index)
        for s in ours:
            x = ours[s].to_numpy()[:, None]
            n = (np.isfinite(x) & np.isfinite(A.to_numpy())).sum(0)
            same = np.where(n < 100, 0, (np.abs(A.to_numpy() - x) < .51).sum(0) / np.maximum(n, 1))
            best[s] = max(best.get(s, (0, "")), (same.max(), A.columns[same.argmax()]))
    by_data = {k: str(s) for s, (share, k) in best.items() if share > 0}
    agree = sum(by_data.get(k) == v for k, v in by_name.items())
    print(f"{len(by_name)} stations matched by name, {agree} of them to the same station by readings; {len(set(by_data) - set(by_name))} more found by readings only")
    ids = sorted(set(by_name) | set(by_data))
    json.dump(ids, open("results/used_station_ids.json", "w"))
    return set(ids)


def seal():
    new, known = pd.read_parquet("data/published_final.parquet"), used_ids()
    new["sealed"] = (new["Datetime"] + pd.Timedelta(hours=max(HS)) < SEEN) | ~new["StationId"].isin(known)
    new.to_parquet("data/published_final.parquet", index=False)
    z = new[new["sealed"]]
    print(f"2025-2026 {len(new):,} rows; sealed {len(z):,} at {z.StationId.nunique()} stations, {z.Datetime.min()} to {z.Datetime.max()}; "
          f"after 18 February 2025 {len(z[z.Datetime >= SEEN]):,} at {z[z.Datetime >= SEEN].StationId.nunique()} stations in {z[z.Datetime >= SEEN].City.nunique()} cities; {len(known)} used stations excluded")


if __name__ == "__main__":
    ids = sorted(set(pq.read_table(F.OUT / "hourly.parquet", columns=["Station ID"])["Station ID"].unique().to_pylist()))
    with ProcessPoolExecutor(2) as ex:
        parts = [x for x in ex.map(station_table, [ids[k:k + 10] for k in range(0, len(ids), 10)]) if x is not None]
    dev = pd.concat([x[x["Datetime"] < SPLIT] for x in parts], ignore_index=True)
    dev.sort_values(["Datetime", "StationId"], kind="stable").reset_index(drop=True).to_parquet("data/published_dev.parquet", index=False)
    print(f"development {len(dev):,} rows, {dev.StationId.nunique()} stations, {dev.City.nunique()} cities; published outcome in {dev.p24.notna().mean():.0%}", flush=True)
    del dev
    new = pd.concat([x[x["Datetime"] >= SPLIT] for x in parts], ignore_index=True)
    new.sort_values(["Datetime", "StationId"], kind="stable").reset_index(drop=True).to_parquet("data/published_final.parquet", index=False)
    del new, parts
    seal()
