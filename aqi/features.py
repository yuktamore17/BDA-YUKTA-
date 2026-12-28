"""Leak-free feature engineering, parallelised per station with Dask.

Every feature at origin t uses only measurements stamped <= t. The one exception
is the calendar of the target hour t+h, which is known in advance.
"""
import dask
import numpy as np
import pandas as pd

from .config import BUCKET_EDGES, HORIZONS, POLLUTANTS

LAGS = [1, 2, 3, 6, 12, 24, 48, 72, 168]
WINDOWS = [6, 24, 72]


def load_raw(path):
    df = pd.read_csv(path, parse_dates=["Datetime"], dtype={"StationId": "string", "AQI_Bucket": "string"})
    df = df.drop(columns="AQI_Bucket")           # derived from AQI: never an input
    df["State"] = df["StationId"].str[:2]
    return df.sort_values(["StationId", "Datetime"], ignore_index=True)


def bucketize(aqi):
    return np.digitize(aqi, BUCKET_EDGES, right=True)


def state_context(df):
    """Per state and hour: sum and count, so a station can exclude itself later."""
    g = df.groupby(["State", "Datetime"])["AQI"]
    return g.agg(ctx_sum="sum", ctx_n="count").reset_index()


def station_features(g, ctx):
    """Features and targets for one station. `ctx` holds that station's state only."""
    station, state = g["StationId"].iloc[0], g["State"].iloc[0]
    idx = pd.date_range(g["Datetime"].min(), g["Datetime"].max(), freq="h")
    g = g.set_index("Datetime")[POLLUTANTS + ["AQI"]].reindex(idx)
    c = ctx.set_index("Datetime")[["ctx_sum", "ctx_n"]].reindex(idx)
    aqi = g["AQI"]
    f = {p: g[p] for p in POLLUTANTS}
    f["aqi"] = aqi
    for k in LAGS:
        f[f"aqi_lag{k}"] = aqi.shift(k)
    for w in WINDOWS:
        r = aqi.rolling(w, min_periods=max(2, w // 3))
        f[f"aqi_mean{w}"], f[f"aqi_std{w}"] = r.mean(), r.std()
    for p in ("PM2.5", "PM10", "O3", "CO"):
        f[f"{p}_mean6"] = g[p].rolling(6, min_periods=2).mean()
        f[f"{p}_mean24"] = g[p].rolling(24, min_periods=8).mean()
    f["aqi_trend6"] = aqi - aqi.shift(6)
    f["aqi_trend24"] = aqi - aqi.shift(24)
    # neighbours: mean AQI of the *other* stations in the state, at t and earlier
    n = c["ctx_n"] - aqi.notna()
    nb = (c["ctx_sum"] - aqi.fillna(0)).where(n > 0) / n.where(n > 0)
    f["nb_n"], f["nb_aqi"] = n.fillna(0), nb
    f["nb_gap"], f["nb_trend6"] = nb - aqi, nb - nb.shift(6)
    f["nb_trend24"] = nb - nb.shift(24)
    out = pd.DataFrame(f, index=idx).astype("float32")
    for h in HORIZONS:
        out[f"y{h}"] = aqi.shift(-h).astype("float32")
    out.insert(0, "StationId", station)
    out.insert(1, "State", state)
    out = out.rename_axis("Datetime").reset_index()
    return out[out["aqi"].notna()]


def build_features(df, scheduler="processes", workers=None):
    ctx = {s: c for s, c in state_context(df).groupby("State")}
    jobs = [dask.delayed(station_features)(g, ctx[g["State"].iloc[0]])
            for _, g in df.groupby("StationId")]
    parts = dask.compute(*jobs, scheduler=scheduler, num_workers=workers)
    return pd.concat(parts, ignore_index=True)


def feature_columns(frame):
    skip = {"StationId", "State", "Datetime"} | {f"y{h}" for h in HORIZONS}
    return [c for c in frame.columns if c not in skip]


def add_calendar(X, origin, h):
    """Calendar of the target hour (known at the origin)."""
    t = origin + pd.Timedelta(hours=h)
    X = X.copy()
    for name, v, period in (("hour", t.dt.hour, 24), ("month", t.dt.month - 1, 12),
                            ("dow", t.dt.day_of_week, 7)):
        a = 2 * np.pi * v.to_numpy() / period
        X[f"{name}_sin"], X[f"{name}_cos"] = np.sin(a), np.cos(a)
    return X.astype("float32")
