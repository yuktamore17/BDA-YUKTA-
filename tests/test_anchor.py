"""The season-anchored correction uses no recent outcome and leaves full-year models alone."""
import numpy as np
import pandas as pd

from aqi.anchor import Anchor, anchored, coverage

T = pd.date_range("2021-01-01", "2023-12-31 21:00", freq="3h").to_numpy()
G = np.where(np.arange(len(T)) % 2, "a", "b")
E = (pd.DatetimeIndex(T).month.isin([11, 12]) & (np.random.default_rng(0).random(len(T)) < .4)).astype(float)
NOW = T >= np.datetime64("2023-10-01")
HALF, YEAR = (np.datetime64("2023-04-01"), np.datetime64("2023-09-30")), (np.datetime64("2022-09-30"), np.datetime64("2023-09-30"))
Z = np.full(NOW.sum(), -2.)


def test_outcomes_of_the_current_season_are_not_used():
    bad = E.copy()
    bad[T >= HALF[1]] = 1 - bad[T >= HALF[1]]
    a, b = (anchored(Z, T[NOW], G[NOW], Anchor(T, G, e), HALF) for e in (E, bad))
    assert np.array_equal(a, b)


def test_raises_risk_only_for_a_season_the_model_has_not_seen():
    A = Anchor(T, G, E)
    assert (anchored(Z, T[NOW], G[NOW], A, HALF) >= Z).all()
    assert anchored(Z, T[NOW], G[NOW], A, HALF)[-1] > -1.5
    assert np.array_equal(anchored(Z, T[NOW], G[NOW], A, YEAR), Z)


def test_coverage():
    assert coverage(np.array(["2023-12-01"], "datetime64[D]"), HALF)[0] == 0
    assert coverage(np.array(["2023-07-01"], "datetime64[D]"), HALF)[0] == 1


def test_missing_outcomes_are_skipped_and_unknown_groups_unchanged():
    e = E.copy()
    e[::5] = np.nan
    out = anchored(Z, T[NOW], np.full(NOW.sum(), "elsewhere"), Anchor(T, G, e), HALF)
    assert np.array_equal(out, Z)
