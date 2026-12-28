import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aqi.config import HORIZONS, POLLUTANTS, TEST_START, TRAIN_END
from aqi.conformal import adaptive_offsets, conformal_quantile, hour_index, published_offsets
from aqi.features import add_calendar, bucketize, build_features, feature_columns
from aqi.gate import global_weights
from aqi.index import cpcb_aqi
from aqi.online import online_combine
from aqi.recent import GASES, base_features, clean, drop_stuck, spatial_features
from aqi.metrics import block_bootstrap_diff
from aqi.severe import gfs_windows, region_shares
from aqi.splits import split_masks

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))


def toy(n=600, stations=("DL001", "DL002", "KA001")):
    rng = np.random.default_rng(0)
    parts = []
    for s in stations:
        g = pd.DataFrame(rng.gamma(2, 40, (n, 12)), columns=POLLUTANTS)
        g.insert(0, "StationId", s)
        g.insert(1, "Datetime", pd.date_range("2018-01-01", periods=n, freq="h"))
        g["AQI"] = rng.gamma(3, 50, n)
        g["State"] = s[:2]
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def test_future_cannot_change_features():
    """Corrupt everything after a cut: features at or before the cut must not move."""
    df, cut = toy(), pd.Timestamp("2018-01-15")
    bad = df.copy()
    bad.loc[bad.Datetime > cut, POLLUTANTS + ["AQI"]] = 9999.0
    a, b = (build_features(x, scheduler="sync") for x in (df, bad))
    cols = feature_columns(a)
    pd.testing.assert_frame_equal(a.loc[a.Datetime <= cut, cols], b.loc[b.Datetime <= cut, cols])


def test_targets_and_neighbours():
    df = toy()
    f = build_features(df, scheduler="sync").set_index(["StationId", "Datetime"])
    raw = df.set_index(["StationId", "Datetime"]).AQI
    t = pd.Timestamp("2018-01-10 05:00")
    for h in HORIZONS:
        assert f.loc[("DL001", t), f"y{h}"] == pytest.approx(raw[("DL001", t + pd.Timedelta(hours=h))], rel=1e-5)
    assert f.loc[("DL001", t), "nb_aqi"] == pytest.approx(raw[("DL002", t)], rel=1e-5)
    assert np.isnan(f.loc[("KA001", t), "nb_aqi"])          # no neighbour in its state
    assert not any("ucket" in c for c in f.columns)


@pytest.mark.parametrize("h", HORIZONS)
def test_splits_disjoint_and_purged(h):
    o = pd.Series(pd.date_range("2018-06-01", "2020-07-01", freq="h"))
    m = split_masks(o, h)
    assert sum(v.astype(int) for v in m.values()).max() == 1
    y = o + pd.Timedelta(hours=h)
    assert y[m["train"]].max() < TRAIN_END <= o[m["gate"] | m["calib"]].min()
    assert y[m["gate"] | m["calib"]].max() < TEST_START <= o[m["test"]].min()


def test_bucket_edges():
    assert bucketize(np.array([50, 51, 100, 200, 300, 400, 401])).tolist() == [0, 1, 1, 2, 3, 4, 5]


def test_adaptive_update_respects_delay():
    n, h = 200, 24
    hour, reg = np.arange(n), np.zeros(n, int)
    s = np.full(n, 100.0)                                    # every interval misses
    q = adaptive_offsets(s, reg, hour, h, np.zeros(6), 0.1)
    assert (q[:h] == 0).all() and q[h] > 0
    s2 = s.copy(); s2[100:] = -100                           # change outcomes from t=100
    q2 = adaptive_offsets(s2, reg, hour, h, np.zeros(6), 0.1)
    assert (q[:100 + h] == q2[:100 + h]).all()


def test_adaptive_recovers_coverage_after_shift():
    rng = np.random.default_rng(1)
    s = np.r_[rng.normal(0, 5, 3000), rng.normal(0, 20, 9000)]
    q0 = np.full(6, conformal_quantile(s[:3000], .1))
    q = adaptive_offsets(s, np.zeros(len(s), int), np.arange(len(s)), 6, q0, .1)
    assert (s[4000:] <= q0[0]).mean() < .7
    assert (s[4000:] <= q[4000:]).mean() == pytest.approx(.9, abs=.02)


def test_global_weights_and_bootstrap():
    rng = np.random.default_rng(2)
    y = rng.normal(size=5000)
    P = np.c_[y + rng.normal(0, .1, 5000), rng.normal(size=5000)]
    assert global_weights(P, y)[0] > .9
    d, lo, hi = block_bootstrap_diff(y, P[:, 1], P[:, 0], pd.date_range("2020", periods=5000, freq="h"))
    assert lo > 0 and lo < d < hi


def test_calendar_uses_target_hour():
    o = pd.Series(pd.to_datetime(["2020-01-01 23:00"]))
    X = add_calendar(pd.DataFrame({"a": [1.0]}), o, 1)
    assert X["hour_cos"].iloc[0] == pytest.approx(1)         # midnight


@pytest.mark.parametrize("unit", ["s", "us", "ns"])
def test_hour_index_steps_by_one(unit):
    t = pd.Series(pd.date_range("2020-01-01", periods=5, freq="h")).astype(f"datetime64[{unit}]")
    assert np.diff(hour_index(t)).tolist() == [1, 1, 1, 1]


def test_online_combine_respects_delay_and_learns():
    rng = np.random.default_rng(3)
    n, h = 3000, 24
    y = rng.gamma(4, 30, n)
    P = np.c_[y + rng.normal(15, 2, n), y + rng.normal(0, 60, n)]     # biased-but-sharp, noisy
    hour, g = np.arange(n), np.zeros(n, int)
    kw = dict(eta=.05, gamma=.99, lr=.5)
    p, w = online_combine(y, P, g, hour, h, **kw)
    assert np.allclose(w[:h], .5) and w[-1, 0] > .95
    assert np.abs(p[1000:] - y[1000:]).mean() < 5                     # bias removed
    y2 = y.copy(); y2[1500:] += 500                                   # change the future only
    p2, _ = online_combine(y2, P, g, hour, h, **kw)
    assert np.array_equal(p[:1500 + h], p2[:1500 + h])


def _grid(n=400, k=4, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2025-03-01", periods=n, freq="h")
    T = {v: pd.DataFrame(rng.gamma(3, 30, (n, k)), t) for v in ("aqi", "PM2.5")}
    T.update(ws=pd.DataFrame(rng.uniform(1, 3, (n, k)), t), wd=pd.DataFrame(rng.uniform(0, 360, (n, k)), t),
             temp=pd.DataFrame(25., t, range(k)), rh=pd.DataFrame(50., t, range(k)))
    return T, [28.6, 28.6, 28.8, 28.4], [77.2, 77.5, 77.2, 77.2]


def test_upwind_picks_the_station_the_wind_comes_from():
    T, lat, lon = _grid()
    T["wd"][:] = 90.0                                        # wind from the east
    F = spatial_features(T, lat, lon)
    assert np.allclose(F["up_aqi"][0], T["aqi"][1], rtol=.01) # station 1 lies due east of 0
    T["wd"][:] = 0.0                                         # from the north
    assert np.allclose(spatial_features(T, lat, lon)["up_aqi"][0], T["aqi"][2], rtol=.01)


def test_recent_features_ignore_the_future():
    T, lat, lon = _grid()
    bad = {k: v.copy() for k, v in T.items()}
    for v in bad.values():
        v.iloc[200:] = 77.0
    a, b = spatial_features(T, lat, lon), spatial_features(bad, lat, lon)
    for k in a:
        pd.testing.assert_frame_equal(a[k].iloc[:200], b[k].iloc[:200])
    g = pd.DataFrame(np.random.default_rng(1).gamma(3, 20, (400, 7)), T["aqi"].index, GASES)
    h = g.copy(); h.iloc[200:] = 500.0
    pd.testing.assert_frame_equal(base_features(g).iloc[:200], base_features(h).iloc[:200])


def test_cpcb_index_known_values():
    t = pd.date_range("2025-01-01", periods=30, freq="h")
    g = pd.DataFrame({"PM2.5": 90.0, "PM10": 100.0, "NO2": 40.0}, t)
    a = cpcb_aqi(g)
    assert a.iloc[-1] == pytest.approx(200) and a.iloc[:15].isna().all()
    assert cpcb_aqi(g.assign(**{"PM2.5": 900.0})).iloc[-1] == 500


def test_co_units_are_reconciled():
    t = pd.Timestamp("2026-12-01")
    r = pd.DataFrame({"location_id": 1, "Datetime": [t, t + pd.Timedelta("1h")], "parameter": "co",
                      "units": ["ppb", "µg/m³"], "value": [0.8, 800.0]})
    assert clean(r)["CO"].tolist() == [0.8, 0.8]


@pytest.mark.parametrize("method,rate", [("aci", .01), ("pi", .01)])
def test_published_rules_reach_target_and_respect_the_delay(method, rate):
    rng = np.random.default_rng(3)
    hour = np.repeat(np.arange(3000), 5)
    s = rng.normal(0, 10, len(hour)) + 8 * (hour > 1000)                  # a shift the margin must follow
    g = np.zeros(len(hour), int)
    calib = [rng.normal(0, 10, 4000)]
    q = published_offsets(s, g, hour, 24, calib, .1, rate, method)
    assert abs((s[hour > 1500] <= q[hour > 1500]).mean() - .9) < .02
    s2 = s.copy()
    s2[hour >= 500] = 1e3                                                  # outcomes known only from hour 524
    assert np.array_equal(q[hour < 524], published_offsets(s2, g, hour, 24, calib, .1, rate, method)[hour < 524])


def test_weather_forecasts_only_use_runs_already_available(tmp_path):
    runs = pd.date_range("2026-01-01", periods=5)
    g = pd.DataFrame([{"run": r, "lead": k, "StationId": "1", **{c: float(i) for c in ("gfs_temp", "gfs_rh", "gfs_u", "gfs_v", "gfs_hpbl")}}
                      for i, r in enumerate(runs) for k in range(6, 103, 6)])
    g.to_parquet(tmp_path / "g.parquet")
    t = pd.to_datetime(["2026-01-03 05:00", "2026-01-03 06:00", "2026-01-04 05:00"])
    w = gfs_windows(pd.DataFrame({"StationId": "1", "Datetime": t}), 24, tmp_path / "g.parquet")
    assert w["gfs_temp"].tolist() == [1, 2, 2]


def test_region_share_leaves_out_the_station_itself():
    m = pd.DataFrame({"Datetime": pd.Timestamp("2026-01-01"), "StationId": ["a", "b", "c"]})
    r = region_shares(m, np.array([350., 100., 250.]), np.ones((3, 3)))
    assert r["reg300"].tolist() == [0, .5, .5] and r["reg200"].tolist() == [.5, 1, .5]


def test_rolling_map_ignores_outcomes_that_have_not_arrived():
    f = importlib.import_module("21_severe_followup")
    rng = np.random.default_rng(0)
    t = pd.date_range("2026-01-01", periods=24 * 100, freq="h").to_numpy()
    part = np.where(np.arange(len(t)) < 480, "calib", "test")
    s = rng.normal(size=len(t))
    e = (s + rng.normal(size=len(t)) > 1).astype(float)
    p = f.rolling(s, e, t, part, 24)
    cut = 480 + 168 * 6                                       # first hour of a refit week
    e2 = e.copy()
    e2[cut - 24 + 1:] = 1 - e2[cut - 24 + 1:]                  # these outcomes are still unknown at that hour
    q = f.rolling(s, e2, t, part, 24)
    assert np.isfinite(p[480:]).all() and np.array_equal(p[480:cut + 168], q[480:cut + 168])


def test_brier_split_adds_up_and_base_rate_shift_is_exact():
    from aqi.severe import murphy, shift_base_rate
    rng = np.random.default_rng(0)
    p = np.repeat(np.linspace(.05, .95, 20), 500)
    e = (rng.random(len(p)) < p).astype(float)
    m = murphy(p, e)
    assert abs(m["reliability"] - m["resolution"] + m["uncertainty"] - ((p - e) ** 2).mean()) < 1e-9
    x = np.linspace(-3, 3, 9)                                    # two normal classes: the posterior is known for any base rate
    post = lambda a: 1 / (1 + (1 - a) / a * np.exp(.5 - x))
    assert np.allclose(shift_base_rate(post(.03), .03, .2), post(.2))


def test_winter_parts_never_overlap_and_targets_stay_inside():
    from aqi.recent import recent_masks
    w = importlib.import_module("23_winter_test")
    t = pd.Series(pd.date_range("2025-02-19", "2026-12-24", freq="h"))
    m = recent_masks(t, 72, **w.DATES)
    assert (np.sum(list(m.values()), 0) <= 1).all()
    end = t + pd.Timedelta(hours=72)
    assert end[m["train"]].max() < w.DATES["train_end"] and end[m["calib"]].max() < w.DATES["test_start"] <= t[m["test"]].min() and end[m["test"]].max() < w.DATES["test_end"]


def test_two_readings_of_the_aqi_rule():
    i = pd.date_range("2025-01-01", periods=24, freq="h")
    flat = pd.DataFrame({"PM2.5": 100.0, "NO2": 20.0, "SO2": 10.0}, i)
    assert cpcb_aqi(flat).iloc[-1] == pytest.approx(cpcb_aqi(flat, "index").iloc[-1])
    varied = flat.assign(**{"PM2.5": np.where(np.arange(24) % 2, 40.0, 220.0)})              # mean 130
    assert cpcb_aqi(varied).iloc[-1] == pytest.approx(300 + 10 / 130 * 100)
    assert cpcb_aqi(varied, "index").iloc[-1] == pytest.approx((50 + 10 / 30 * 50 + 300 + 100 / 130 * 100) / 2)


def test_holdout_windows_end_before_the_quarter_and_held_out_weeks_are_purged():
    sys.path.insert(0, "scripts")
    H = importlib.import_module("31_holdout")
    t = pd.Series(pd.date_range("2018-01-01", "2024-12-31", freq="3h"))
    for q in H.QUARTERS:
        for name, (a, b) in H.windows(q).items():
            tr, ga = H.split_window(t, a, b)
            out = t + pd.Timedelta(hours=24)
            assert out[np.r_[tr, ga]].max() < b <= q.start_time and t[np.r_[tr, ga]].min() >= a
            assert name != "C" or b == q.start_time - pd.DateOffset(years=1)
            weeks = lambda i: set((np.r_[t[i].to_numpy(), out[i].to_numpy()] - np.datetime64(a)) // np.timedelta64(7, "D"))
            assert not weeks(tr) & weeks(ga)


def test_live_cleaning_never_uses_later_hours():
    s = pd.Series([1.0, 2, 3, *[7.0] * 30, 4, 5])
    full, live = drop_stuck(s), drop_stuck(s, live=True)
    assert full.isna().sum() == 30 and live.isna().sum() == 7                # live: from the 24th repeat on
    for t in range(1, len(s)):
        pd.testing.assert_series_equal(drop_stuck(s[:t], live=True), live[:t])
