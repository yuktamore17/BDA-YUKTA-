"""Automated leakage checks on the real tables. Every check is also run on a planted leak, which it must catch.

Writes results/leakage_checks.csv and exits with an error if a check fails or a planted leak goes unnoticed.
"""
import importlib
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from aqi.features import bucketize
from aqi.index import cpcb_aqi
from aqi.recent import GASES, LIMITS, base_features, drop_stuck, load_clean, recent_masks
from aqi.splits import split_masks

W21, W31 = (importlib.import_module(k) for k in ("21_severe_followup", "31_holdout"))
H, rng = 24, np.random.default_rng(0)


def raw_station(k=1):
    s = int(pd.read_parquet("data/era_recent_all.parquet", columns=["StationId"])["StationId"].unique()[k])
    g = load_clean("data/recent_hourly.parquet", [s]).droplevel(0)[GASES]
    return g.asfreq("h").iloc[:4000]


def looks_ahead(build, g, tries=12):
    """Replace everything after a random hour by noise and count inputs up to that hour that change."""
    ref, bad = build(g), 0
    for t in rng.integers(400, len(g) - 200, tries):
        z = g.copy()
        z.iloc[t + 1:] = rng.uniform(1, 300, z.iloc[t + 1:].shape)
        a, b = ref.iloc[:t + 1].to_numpy(float), build(z).iloc[:t + 1].to_numpy(float)
        bad += int((~((a == b) | (np.isnan(a) & np.isnan(b)) | (np.abs(a - b) < 1e-6))).sum())
    return bad


def cleaned(live):
    return lambda g: base_features(pd.DataFrame({v: drop_stuck(g[v].where(g[v].between(*LIMITS[v])), live=live) for v in GASES}))


def stuck(g):
    """A station with a sensor that freezes, so that the cleaning step has work to do."""
    g = g.copy()
    for a in range(300, len(g) - 100, 150):
        g.iloc[a:a + 60, 0] = 77.7
    return g


def outcome_shift(t, x="aqi", y="y24"):
    """Share of outcomes that equal the AQI of the same station 24 h later."""
    k = t.set_index(["StationId", "Datetime"])[x]
    k = k[~k.index.duplicated()]
    later = k.reindex(pd.MultiIndex.from_arrays([t["StationId"], t["Datetime"] + pd.Timedelta(hours=H)])).to_numpy()
    ok = np.isfinite(later) & t[y].notna().to_numpy()
    return float((np.abs(later[ok] - t[y].to_numpy()[ok]) < .01).mean())


def outcome_exact(t, stations=40):
    """The same share for the holdout, against the outcome rebuilt from the archive with the full cleaning that outcomes use.

    Inputs drop a stuck sensor later than outcomes do, so comparing with the input AQI would show 1 difference in 2,000 (42_data_checks.py).
    """
    F, ids, same, n = importlib.import_module("30_fetch_cpcb"), sorted(t["StationId"].unique()), {"y": 0, "z": 0}, 0
    ids = [str(i) for i in rng.choice(ids, stations, replace=False)]
    d = pd.read_parquet(F.OUT / "hourly.parquet", columns=["Station ID", "Timestamp", *F.COLS], filters=[("Station ID", "in", ids)]).rename(columns=F.COLS)
    d["Datetime"] = pd.DatetimeIndex(d["Timestamp"]).tz_localize(None) + pd.Timedelta(hours=1)
    for s, g in d.groupby("Station ID"):
        g = g.drop_duplicates("Datetime").set_index("Datetime").sort_index()[GASES].astype("float64")
        g = g[(g.index >= F.FROM) & (g.index < F.TO)].asfreq("h")
        full = cpcb_aqi(pd.DataFrame({v: drop_stuck(g[v].where(g[v].between(*LIMITS[v]))) for v in GASES}))
        k = t[t["StationId"] == s]
        later = full.reindex(k["Datetime"] + pd.Timedelta(hours=H)).to_numpy()
        n += len(k)
        same["y"] += int((np.abs(later - k["y"].to_numpy()) < .01).sum())
        same["z"] += int((np.abs(later - k["y"].shift(-1).to_numpy()) < .01).sum())
    return 1 - same["y"] / n, 1 - same["z"] / n


def crossings(t, masks, order=("train", "calib", "test")):
    """Rows of an earlier part whose outcome comes after the first origin of the test part, plus rows in two parts."""
    M = {k: np.asarray(v) for k, v in masks.items()}
    first = t[M["test"]].min()
    late = sum(int((t[M[k]] + pd.Timedelta(hours=H) > first).sum()) for k in M if k != "test")
    return late + int((sum(m.astype(int) for m in M.values()) > 1).sum())


def map_uses_late_outcomes(delay):
    """Change outcomes that have not arrived at the update; the forecasts must not move."""
    n = 24 * 7 * 12
    t = np.datetime64("2026-01-01T00") + np.arange(n) * np.timedelta64(1, "h")
    part = np.where(np.arange(n) < 24 * 14, "calib", "test")
    s, e = rng.normal(size=n), (rng.random(n) < .3).astype(float)
    a = W21.rolling(s, e, t, part, delay)
    start, bad = 24 * 14, 0
    for w in range(1, 9):
        now = start + w * 168
        z = e.copy()
        z[now - H + 1:] = 1 - z[now - H + 1:]
        b = W21.rolling(s, z, t, part, delay)
        bad += int((np.abs(a[start:now + 168] - b[start:now + 168]) > 1e-12).sum())
    return bad


def proxies(X, y):
    """Best ROC area of a single input for hours that later exceed 300. Near 1 means that it fixes the outcome."""
    e = y > 300
    auc = {c: roc_auc_score(e[np.isfinite(v)], v[np.isfinite(v)]) for c, v in ((c, X[c].to_numpy(float)) for c in X) if np.isfinite(v).sum() > 1000 and 0 < e[np.isfinite(v)].mean() < 1}
    top = max(auc, key=lambda c: max(auc[c], 1 - auc[c]))
    return max(auc[top], 1 - auc[top]), top


def main():
    rows = []

    def check(stage, name, value, limit, planted_name, planted):
        rows.append({"stage": stage, "check": name, "result": value, "allowed": limit, "passed": value <= limit, "planted leak": planted_name, "planted result": planted, "caught": planted > limit})
        print(rows[-1], flush=True)

    g = stuck(raw_station())
    check("Preprocessing", "Inputs that change when later readings change, cleaning as in both newer data sets", looks_ahead(cleaned(True), g), 0, "Cleaning that blanks a stuck run from its first hour", looks_ahead(cleaned(False), g))
    check("Features", "Inputs that change when later readings change", looks_ahead(base_features, raw_station()), 0, "A centred 6 h mean", looks_ahead(lambda x: base_features(x).assign(leak=cpcb_aqi(x).rolling(6, center=True, min_periods=1).mean()), raw_station()))
    old = pd.read_parquet("data/era_old.parquet", columns=["StationId", "Datetime", "aqi", "y24"])
    new = pd.read_parquet("data/era_recent.parquet", columns=["StationId", "Datetime", "aqi", "aqi_full", "y24", "y72"])
    hold = pd.read_parquet("data/holdout.parquet")
    for name, t, y in (("2015-2019", old, "y24"), ("2025-2026", new.assign(aqi=new["aqi_full"]), "y24")):
        check("Outcomes", f"Share of outcomes that are not the AQI 24 h later, {name}", 1 - outcome_shift(t, y=y), .01, "Outcome shifted by one row", 1 - outcome_shift(t.assign(z=t.groupby("StationId")[y].shift(-1).fillna(0)), y="z"))
    check("Outcomes", "Share of outcomes that are not the AQI 24 h later, holdout (40 stations)", *(lambda v: (v[0], 0, "Outcome shifted by one row", v[1]))(outcome_exact(hold)))
    f = pd.read_parquet("data/features.parquet", columns=["Datetime"])["Datetime"]
    shuffled = lambda t: {"train": (r := rng.random(len(t))) < .8, "test": r >= .8}
    for name, t, m in (("2019-2020", f, split_masks(f, H)), ("2026", new["Datetime"], recent_masks(new["Datetime"], H)), ("winter", new["Datetime"], recent_masks(new["Datetime"], H, train_end=pd.Timestamp("2025-08-01"), test_start=pd.Timestamp("2025-10-01"), test_end=pd.Timestamp("2026-04-01")))):
        check("Splitting", f"Rows that cross into the test period or sit in two parts, {name}", crossings(t, m), 0, "Random split", crossings(t, shuffled(t)))
    bad = planted = 0
    for q in W31.QUARTERS:
        for a, b in W31.windows(q).values():
            tr, ga = W31.split_window(hold["Datetime"], a, b)
            last = hold["Datetime"].to_numpy()[np.r_[tr, ga]].max() + np.timedelta64(H, "h")
            bad += int(last >= q.start_time)
            planted += int(b + pd.Timedelta(hours=H) > q.start_time)
    check("Splitting", "Holdout windows with an outcome inside the test quarter (of 72)", bad, 0, "Windows cut by issue time only", planted)
    check("Calibration", "Forecasts that change when outcomes not yet known change", map_uses_late_outcomes(H), 0, "Map that ignores the 24 h delay", map_uses_late_outcomes(0))
    # an input that ranks the events almost perfectly would be a hidden proxy of the outcome
    i = rng.choice(len(hold), 200_000, replace=False)
    X, y = hold.iloc[i].drop(columns=[c for c in W31.KEEP if c in hold]), hold["y"].to_numpy(float)[i]
    v, top = proxies(X, y)
    v2, top2 = proxies(X.assign(future_category=bucketize(y).astype(float)), y)
    check("Proxies", f"ROC area of the best single input ({top})", round(v, 4), .99, f"Category of the outcome ({top2})", round(v2, 4))
    R = pd.DataFrame(rows)
    R.to_csv("results/leakage_checks.csv", index=False)
    print(R.drop(columns=["check", "planted leak"]).to_string())
    sys.exit(0 if (R["passed"] & R["caught"]).all() else 1)


if __name__ == "__main__":
    main()
