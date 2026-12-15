import numpy as np
import pandas as pd

from dqmon.data import batch
from dqmon.monitor import Monitor, psi, static_rules


def _trained():
    rng = np.random.default_rng(0)
    m = Monitor()
    for d in range(28):
        df, _ = batch(d, rng)
        m.learn(df, (pd.Timestamp("2026-01-01") + pd.Timedelta(days=d)).dayofweek)
    return m, rng


def _checks(m, rng, incident, day=35):
    df, late = batch(day, rng, incident)
    wd = (pd.Timestamp("2026-01-01") + pd.Timedelta(days=day)).dayofweek
    return {a.check for a in m.check(df, wd, late)}


def test_psi_zero_for_same_distribution():
    x = np.random.default_rng(1).normal(size=5000)
    bins = np.r_[-np.inf, np.quantile(x, np.linspace(0.1, 0.9, 9)), np.inf]
    assert psi(x, x, bins) < 0.01


def test_clean_batch_raises_nothing():
    m, rng = _trained()
    assert _checks(m, rng, None) == set()


def test_each_incident_type_is_caught_by_the_right_check():
    expected = {"null_spike": "nulls", "schema_change": "schema", "duplicate_keys": "uniqueness", "unit_change": "drift",
                "new_category": "new_category", "late_arrival": "freshness", "volume_drop": "volume"}
    for incident, check in expected.items():
        m, rng = _trained()
        assert check in _checks(m, rng, incident), incident


def test_static_rules_miss_silent_failures():
    rng = np.random.default_rng(3)
    df, late = batch(40, rng, "unit_change")
    assert static_rules(df, late) == []      # amounts 100x too big pass every hard-coded rule


def test_holiday_calendar_suppresses_expected_dip():
    m, rng = _trained()
    m.holidays = {"2026-02-16"}
    df, late = batch(46, rng)                # Family Day: volume is ~30% lower by design
    assert "volume" not in {a.check for a in m.check(df, 0, late, "2026-02-16")}
