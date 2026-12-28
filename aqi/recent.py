"""Features shared by the 2015-2020 and 2025-2026 data, plus weather and upwind neighbours."""
import numpy as np
import pandas as pd

from .config import BLOCK_DAYS, HORIZONS
from .features import LAGS, WINDOWS
from .index import cpcb_aqi

GASES = ["PM2.5", "PM10", "NO", "NO2", "SO2", "O3", "CO"]
NAMES = {"pm25": "PM2.5", "pm10": "PM10", "no": "NO", "no2": "NO2", "so2": "SO2", "o3": "O3", "co": "CO",
         "temperature": "temp", "relativehumidity": "rh", "wind_speed": "ws", "wind_direction": "wd"}
LIMITS = {"PM2.5": (0, 1000), "PM10": (0, 1000), "NO": (0, 500), "NO2": (0, 500), "SO2": (0, 200), "O3": (0, 500),
          "CO": (0, 50), "temp": (-10, 55), "rh": (1, 100), "ws": (0, 30), "wd": (0, 360)}
TRAIN_END, TEST_START = pd.Timestamp("2026-04-01"), pd.Timestamp("2026-07-01")
RADIUS_KM, DECAY_KM = 150, 40


def clean(raw):
    """Long archive rows -> one hourly column per variable, in ug/m3 (CO in mg/m3).

    Until December 2026 the archive labelled CPCB gases "ppb" although the numbers were
    ug/m3 (mg/m3 for CO): when the label changed, values at the same stations did not.
    CO alone was rescaled, so only its relabelled rows need converting. NOx is unusable.
    """
    r = raw[raw["parameter"].isin(NAMES)].copy()
    r["var"] = r["parameter"].map(NAMES)
    r.loc[(r["var"] == "CO") & (r["units"] != "ppb"), "value"] /= 1000
    lo, hi = (r["var"].map({k: v[i] for k, v in LIMITS.items()}) for i in (0, 1))
    r = r[(r["value"] >= lo) & (r["value"] <= hi)]
    w = r.groupby(["location_id", "Datetime", "var"])["value"].mean().unstack("var")
    return w.reindex(columns=list(NAMES.values()))


def load_clean(path, ids, step=20):
    """`clean` applied a few stations at a time, to keep memory low."""
    return pd.concat([clean(pd.read_parquet(path, filters=[("location_id", "in", ids[k:k + step])]))
                      for k in range(0, len(ids), step)]).sort_index()


def drop_stuck(s, hours=24, live=False):
    """Blank a sensor that repeats exactly the same value for a day or more.

    The default blanks the whole run, including hours at which nobody could know yet that the sensor was
    stuck. That is right for outcomes. Inputs need live=True, which blanks from the `hours`-th repeat on.
    """
    run = s.groupby((s != s.shift()).cumsum())
    return s.where((run.cumcount() + 1 if live else run.transform("size")) < hours)


def base_features(g):
    """Same inputs for both eras. `g`: one station, hourly index, GASES columns."""
    f = {p: g[p] for p in GASES}
    aqi = cpcb_aqi(g)
    f["aqi"] = aqi
    for k in LAGS:
        f[f"aqi_lag{k}"] = aqi.shift(k)
    for w in WINDOWS:
        r = aqi.rolling(w, min_periods=max(2, w // 3))
        f[f"aqi_mean{w}"], f[f"aqi_std{w}"] = r.mean(), r.std()
    for p in ("PM2.5", "PM10", "O3", "CO"):
        f[f"{p}_mean6"] = g[p].rolling(6, min_periods=2).mean()
        f[f"{p}_mean24"] = g[p].rolling(24, min_periods=8).mean()
    f["aqi_trend6"], f["aqi_trend24"] = aqi - aqi.shift(6), aqi - aqi.shift(24)
    return pd.DataFrame(f, index=g.index)


def targets(aqi):
    return pd.DataFrame({f"y{h}": aqi.shift(-h) for h in HORIZONS})


def geometry(lat, lon):
    """Distance (km) and bearing (radians, clockwise from north) from station i to j."""
    a, o = np.radians(lat), np.radians(lon)
    dla, dlo = a[None] - a[:, None], o[None] - o[:, None]
    q = np.sin(dla / 2) ** 2 + np.cos(a[:, None]) * np.cos(a[None]) * np.sin(dlo / 2) ** 2
    bearing = np.arctan2(np.sin(dlo) * np.cos(a[None]),
                         np.cos(a[:, None]) * np.sin(a[None]) - np.sin(a[:, None]) * np.cos(a[None]) * np.cos(dlo))
    return 12742 * np.arcsin(np.sqrt(q)), bearing


def weighted(V, W):
    """Per hour, weighted mean of the available columns. V: (T, N); W: (N, N)."""
    ok = np.isfinite(V)
    den = ok.astype("float32") @ W.T
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 1e-6, np.where(ok, V, 0) @ W.T / den, np.nan)


def spatial_features(T, lat, lon):
    """Weather and neighbour inputs. `T`: dict of (time x station) frames, same shape.

    The wind is a distance-weighted regional vector mean, because single anemometers are
    noisy. A neighbour j counts as upwind of i in proportion to cos^2 of the angle between
    the bearing i->j and the direction the wind blows from.
    """
    D, B = geometry(np.asarray(lat, float), np.asarray(lon, float))
    near = np.exp(-D / DECAY_KM) * (D < RADIUS_KM)
    other = near * (1 - np.eye(len(D)))
    A = {k: v.to_numpy("float32") for k, v in T.items()}
    wd = np.radians(A["wd"])
    u, v = weighted(A["ws"] * np.sin(wd), near), weighted(A["ws"] * np.cos(wd), near)
    out = {"wind_from_e": u, "wind_from_n": v, "wind_speed": np.hypot(u, v),
           "calm": weighted(A["ws"], near), "temp": weighted(A["temp"], near), "rh": weighted(A["rh"], near)}
    frm = np.arctan2(u, v)
    for key, name in (("aqi", "aqi"), ("PM2.5", "pm")):
        V = A[key]
        out[f"near_{name}"] = weighted(V, other)
        ok = np.isfinite(V)
        up = np.full(V.shape, np.nan, "float32")
        for i in range(V.shape[1]):
            j = np.flatnonzero(other[i])
            if len(j):
                c = np.cos(B[i, j][None] - frm[:, [i]])
                w = np.where(ok[:, j] & np.isfinite(c), np.maximum(c, 0) ** 2 * other[i, j], 0)
                s = w.sum(1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    up[:, i] = np.where(s > 1e-4, (w * np.where(ok[:, j], V[:, j], 0)).sum(1) / s, np.nan)
        out[f"up_{name}"] = up
    idx, col = T["aqi"].index, T["aqi"].columns
    F = {k: pd.DataFrame(x, idx, col) for k, x in out.items()}
    F["up_gap"], F["near_gap"] = F["up_aqi"] - T["aqi"], F["near_aqi"] - T["aqi"]
    F["up_pm_trend6"] = F["up_pm"] - F["up_pm"].shift(6)
    F["temp_change24"] = F["temp"] - F["temp"].shift(24)
    F["wind_mean24"] = F["wind_speed"].rolling(24, min_periods=8).mean()
    F["rh_mean24"] = F["rh"].rolling(24, min_periods=8).mean()
    return F


WEATHER = ["wind_from_e", "wind_from_n", "wind_speed", "calm", "temp", "rh", "temp_change24", "wind_mean24", "rh_mean24"]
UPWIND = ["near_aqi", "near_pm", "near_gap", "up_aqi", "up_pm", "up_gap", "up_pm_trend6"]


def recent_masks(origin, h, train_end=TRAIN_END, test_start=TEST_START, test_end=None):
    """Chronological parts for 2025-2026, purged as in aqi/splits.py."""
    end = origin + pd.Timedelta(hours=h)
    size = pd.Timedelta(days=BLOCK_DAYS)
    block = (origin - train_end) // size
    mid = (origin >= train_end) & (end < test_start) & (block == (end - train_end) // size)
    test = origin >= test_start
    if test_end is not None:
        test &= end < test_end
    return {"train": (end < train_end).to_numpy(), "gate": (mid & (block % 2 == 0)).to_numpy(),
            "calib": (mid & (block % 2 == 1)).to_numpy(), "test": test.to_numpy()}
