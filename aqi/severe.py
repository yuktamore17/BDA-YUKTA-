"""Inputs, calibration and scores for P(AQI > 300)."""
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score

LIMIT = 300
REGION = ["reg200", "reg300", "reg_q90", "nat300"]
GFS = ["gfs_wind", "gfs_u", "gfs_v", "gfs_temp", "gfs_rh", "gfs_hpbl", "gfs_hpbl_min", "gfs_vent"]


def region_shares(meta, aqi, near):
    """Share of the *other* stations above 200 and 300 at the forecast hour, and the regional 90th percentile.

    near: (N, N) 0/1 matrix over sorted station ids, saying which stations belong to each station's region.
    """
    T = pd.DataFrame({"t": meta["Datetime"].to_numpy(), "s": meta["StationId"].to_numpy(), "a": aqi}).pivot(index="t", columns="s", values="a")
    V = T.to_numpy("float32")
    ok = np.isfinite(V).astype("float32")
    W = near.astype("float32").copy()
    np.fill_diagonal(W, 0)
    n = ok @ W.T
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for k in (200, 300):
            out[f"reg{k}"] = np.where(n > 0, (V > k).astype("float32") @ W.T / n, np.nan)
        hot = (V > 300).astype("float32")
        out["nat300"] = (hot.sum(1, keepdims=True) - hot) / np.maximum(ok.sum(1, keepdims=True) - ok, 1)
    q = np.full_like(V, np.nan)
    near_self = (W > 0) | np.eye(len(W), dtype=bool)
    for pattern in np.unique(near_self, axis=0):
        cols = np.flatnonzero((near_self == pattern).all(1))
        block = V[:, pattern]
        good = np.isfinite(block).any(1)
        q[np.ix_(good, cols)] = np.nanquantile(block[good], .9, axis=1)[:, None]
    out["reg_q90"] = q
    i, j = T.index.get_indexer(meta["Datetime"]), T.columns.get_indexer(meta["StationId"])
    return pd.DataFrame({k: out[k][i, j] for k in REGION}, index=meta.index).astype("float32")


def gfs_windows(meta, h, path="data/gfs.parquet", delay=6):
    """Mean GFS forecast over the 24 h up to t + h (6 h to t + h if h < 24), from the latest 00 UTC run
    started at least `delay` hours before t."""
    g = pd.read_parquet(path)
    g["gfs_wind"] = np.hypot(g["gfs_u"], g["gfs_v"])
    g["gfs_vent"] = g["gfs_wind"] * g["gfs_hpbl"]
    runs, sts = np.sort(g["run"].unique()), np.sort(g["StationId"].unique())
    leads = np.sort(g["lead"].unique())
    names = ["gfs_wind", "gfs_u", "gfs_v", "gfs_temp", "gfs_rh", "gfs_hpbl", "gfs_vent"]
    A = np.full((len(runs), len(sts), len(leads), len(names)), np.nan, "float32")
    A[np.searchsorted(runs, g["run"]), np.searchsorted(sts, g["StationId"]), np.searchsorted(leads, g["lead"])] = g[names]
    t = pd.DatetimeIndex(meta["Datetime"])
    run = (t - pd.Timedelta(hours=delay)).floor("D")
    r = pd.Index(runs).get_indexer(run)
    s = pd.Index(sts).get_indexer(meta["StationId"].astype(str))
    age = ((t - run) / pd.Timedelta(hours=1)).to_numpy().astype(int)            # 6 to 29
    out = np.full((len(meta), len(GFS)), np.nan, "float32")
    for a in np.unique(age):
        end = a + h
        use = (leads <= end + 3) & (leads > end + 3 - max(min(h, 24), 6))
        i = np.flatnonzero((age == a) & (r >= 0) & (s >= 0))
        B = A[r[i], s[i]][:, use]
        m = B.mean(1)
        out[i] = np.c_[m[:, :6], B[:, :, 5].min(1), m[:, 6]]
    return pd.DataFrame(out, index=meta.index, columns=GFS)


def calibrate(score, event):
    """Monotone map from any score to a probability, fitted on calibration rows."""
    return IsotonicRegression(y_min=1e-4, y_max=1 - 1e-4, out_of_bounds="clip").fit(score, event)


def week_bootstrap(days, values, n=1000, seed=0):
    """Mean and 95 % interval of a per-row quantity, resampling weeks."""
    _, g = np.unique(np.asarray(days).astype("datetime64[W]"), return_inverse=True)
    s, c = np.bincount(g, values), np.bincount(g)
    pick = np.random.default_rng(seed).integers(0, len(s), (n, len(s)))
    b = s[pick].sum(1) / c[pick].sum(1)
    return values.mean(), *np.percentile(b, [2.5, 97.5])


def event_scores(score, prob, event, low, budget):
    """Scores for one model. budget: number of alerts allowed among hours that start at or below 300."""
    r = {"brier": np.mean((prob - event) ** 2), "ap": average_precision_score(event, score),
         "brier_low": np.mean((prob - event)[low] ** 2), "ap_low": average_precision_score(event[low], score[low]),
         "mean_prob": prob.mean(), "event_rate": event.mean()}
    s, e = score[low], event[low]
    cut = np.partition(s, -budget)[-budget]
    above, tie = s > cut, s == cut                       # share the remaining alerts among ties
    hits = e[above].sum() + e[tie].mean() * (budget - above.sum())
    return {**r, "detected_at_budget": hits / e.sum(), "precision_at_budget": hits / budget}


def murphy(prob, event, bins=20):
    """Brier score split into reliability (lower is better), resolution (higher is better) and uncertainty.

    BS = REL - RES + UNC up to the spread of forecasts inside a bin (Murphy 1973). Bins hold equal numbers of forecasts.
    """
    o = np.argsort(prob, kind="stable")
    b = np.empty(len(prob), int)
    b[o] = np.arange(len(prob)) * bins // len(prob)
    n = np.bincount(b, minlength=bins)
    f, e = np.bincount(b, prob, bins) / n, np.bincount(b, event, bins) / n
    m, w = event.mean(), n / len(prob)
    return {"reliability": float((w * (f - e) ** 2).sum()), "resolution": float((w * (e - m) ** 2).sum()), "uncertainty": float(m * (1 - m))}


def shift_base_rate(prob, old, new):
    """Correct a probability for a change of base rate, assuming the inputs of events and non-events keep their distributions."""
    z = np.log(prob / (1 - prob)) + np.log(new / (1 - new)) - np.log(old / (1 - old))
    return 1 / (1 + np.exp(-z))
