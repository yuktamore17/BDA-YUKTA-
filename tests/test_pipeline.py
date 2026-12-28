import numpy as np
import pandas as pd
import pytest

from aqi.config import HORIZONS, POLLUTANTS, TEST_START, TRAIN_END
from aqi.conformal import adaptive_offsets, conformal_quantile, hour_index
from aqi.features import add_calendar, bucketize, build_features, feature_columns
from aqi.gate import global_weights
from aqi.online import online_combine
from aqi.metrics import block_bootstrap_diff
from aqi.splits import split_masks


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
