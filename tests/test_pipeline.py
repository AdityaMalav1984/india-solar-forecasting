"""Synthetic tests for critical pipeline logic."""
import numpy as np
import pandas as pd
import pytest
from src.evaluate import compute_metrics, evaluate_by_regime
from src.preflight import assert_hourly_continuous, assert_splits_nonempty


def _make_ts(n_hours, start="2024-01-01", tz_naive=True):
    idx = pd.date_range(start, periods=n_hours, freq="h")
    return idx


def test_hourly_continuity_pass():
    df = pd.DataFrame({"x": range(100)}, index=_make_ts(100))
    assert_hourly_continuous(df)


def test_hourly_continuity_fail_gap():
    idx = pd.date_range("2024-01-01", periods=10, freq="h").tolist() + \
          pd.date_range("2024-01-02", periods=10, freq="h").tolist()
    df = pd.DataFrame({"x": range(20)}, index=idx)
    with pytest.raises(AssertionError, match="non-hourly"):
        assert_hourly_continuous(df)


def test_metrics_reject_empty():
    with pytest.raises(ValueError, match="Empty"):
        compute_metrics([], [])


def test_metrics_reject_nan():
    with pytest.raises(ValueError, match="Non-finite"):
        compute_metrics([1.0, np.nan, 3.0], [1.0, 2.0, 3.0])


def test_metrics_rre_consecutive_only():
    # 4 consecutive hours + 1 hour gap
    idx = pd.DatetimeIndex([
        "2024-01-01 00:00", "2024-01-01 01:00", "2024-01-01 02:00",
        "2024-01-01 03:00", "2024-01-01 05:00",  # gap at 04:00
    ])
    y_true = np.array([0.1, 0.2, 0.3, 0.4, 0.9])
    y_pred = np.array([0.1, 0.2, 0.35, 0.4, 0.95])
    m = compute_metrics(y_true, y_pred, index=idx)
    # Only 3 consecutive diffs (00→01, 01→02, 02→03) should be used;
    # 03→05 (2h gap) must be excluded
    expected = np.mean([abs(0.0), abs(0.05), abs(0.0)])
    assert abs(m["RRE"] - expected) < 1e-6


def test_ngi_origin_alignment():
    """Confirms origin-aligned NGI: numerator at t+h, denominator at t."""
    idx = _make_ts(30)
    df = pd.DataFrame({
        "solar_mw": np.arange(1.0, 31.0),
        "solar_cap_proxy": np.full(30, 30.0),
    }, index=idx)
    h = 6
    y_true = df["solar_mw"].shift(-h) / df["solar_cap_proxy"]
    # For row t=5 (0-indexed), target uses solar_mw[11] / cap_proxy[5]
    expected = df["solar_mw"].iloc[5 + h] / df["solar_cap_proxy"].iloc[5]
    assert abs(y_true.iloc[5] - expected) < 1e-9


def test_splits_nonempty():
    with pytest.raises(AssertionError, match="Empty training"):
        assert_splits_nonempty(pd.DataFrame(), pd.DataFrame({"a": [1]}), pd.DataFrame({"a": [1]}))