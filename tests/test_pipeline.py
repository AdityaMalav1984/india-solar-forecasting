"""Synthetic tests for critical pipeline logic."""
import numpy as np
import pandas as pd
import pytest
from src.evaluate import compute_metrics, compute_quantile_metrics
from src.preflight import (
    assert_hourly_continuous, assert_splits_nonempty, assert_no_future_proxy_leak,
)
from src.align_datasets import (
    resample_to_hourly, detect_source_frequency_minutes,
)


def _make_ts(n, start="2024-01-01"):
    return pd.date_range(start, periods=n, freq="h")


# ---- Grid-India resampling ----

def test_resample_10sec_to_hourly():
    """10-second data must produce full hourly coverage."""
    idx = pd.date_range("2024-01-01", periods=360, freq="10s")  # 1 hour
    df = pd.DataFrame({"solar_mw": 100.0}, index=idx)
    freq = detect_source_frequency_minutes(df)
    assert freq < 1.0
    out = resample_to_hourly(df, freq)
    assert out["solar_mw"].notna().sum() == 1
    assert abs(out["solar_mw"].iloc[0] - 100.0) < 1.0


def test_resample_5min_to_hourly():
    """5-minute data must pass 80% coverage."""
    idx = pd.date_range("2024-01-01", periods=12, freq="5min")
    df = pd.DataFrame({"solar_mw": np.arange(12.0)}, index=idx)
    freq = detect_source_frequency_minutes(df)
    assert 4.5 < freq < 5.5
    out = resample_to_hourly(df, freq)
    assert out["solar_mw"].notna().sum() == 1


def test_resample_already_hourly_passthrough():
    """Hourly data must NOT fail 80% coverage."""
    idx = _make_ts(10)
    df = pd.DataFrame({"solar_mw": np.arange(10.0)}, index=idx)
    freq = detect_source_frequency_minutes(df)
    assert freq >= 45
    out = resample_to_hourly(df, freq)
    assert out["solar_mw"].notna().sum() == 10


# ---- Preflight ----

def test_hourly_continuity_fail_gap():
    idx = list(_make_ts(10)) + list(pd.date_range("2024-01-02", periods=10, freq="h"))
    df = pd.DataFrame({"x": range(20)}, index=idx)
    with pytest.raises(AssertionError, match="non-hourly"):
        assert_hourly_continuous(df)


def test_no_future_proxy_leak():
    with pytest.raises(AssertionError, match="Future proxy leak"):
        assert_no_future_proxy_leak(["solar_cap_proxy", "T2M"])
    assert_no_future_proxy_leak(["T2M", "SZA"])  # passes


def test_splits_nonempty_fail():
    with pytest.raises(AssertionError, match="Empty training"):
        assert_splits_nonempty(pd.DataFrame(), pd.DataFrame({"a": [1]}),
                               pd.DataFrame({"a": [1]}))


# ---- Metrics ----

def test_metrics_reject_empty():
    with pytest.raises(ValueError, match="Empty"):
        compute_metrics([], [])


def test_metrics_reject_nan():
    with pytest.raises(ValueError, match="Non-finite"):
        compute_metrics([1.0, np.nan, 3.0], [1.0, 2.0, 3.0])


def test_metrics_rre_consecutive_only():
    """CORRECTED: only consecutive timestamps contribute to RRE."""
    idx = pd.DatetimeIndex([
        "2024-01-01 00:00", "2024-01-01 01:00", "2024-01-01 02:00",
        "2024-01-01 03:00", "2024-01-01 05:00",  # gap at 04:00
    ])
    y_true = np.array([0.1, 0.2, 0.3, 0.4, 0.9])
    y_pred = np.array([0.1, 0.2, 0.35, 0.4, 0.95])
    m = compute_metrics(y_true, y_pred, index=idx)
    # true ramps: [0.1, 0.1, 0.1]; pred ramps: [0.1, 0.15, 0.05]
    # errors: [0, 0.05, 0.05]; mean = 0.0333
    assert abs(m["RRE"] - 0.033333) < 1e-4


def test_quantile_metrics_validation():
    with pytest.raises(ValueError, match="length mismatch"):
        compute_quantile_metrics([1, 2, 3], [1, 2], [1, 2, 3], [1, 2, 3])
    with pytest.raises(ValueError, match="Non-finite"):
        compute_quantile_metrics([1, np.nan], [1, 2], [1, 2], [1, 2])


# ---- NGI origin alignment (cross-model invariant) ----

def test_ngi_origin_alignment():
    """Confirms numerator at t+h, denominator at t."""
    df = pd.DataFrame({
        "solar_mw": np.arange(1.0, 31.0),
        "solar_cap_proxy": np.full(30, 30.0),
    }, index=_make_ts(30))
    h = 6
    y = df["solar_mw"].shift(-h) / df["solar_cap_proxy"]
    expected = df["solar_mw"].iloc[5 + h] / df["solar_cap_proxy"].iloc[5]
    assert abs(y.iloc[5] - expected) < 1e-9

# Add these to the existing tests file

def test_unseen_tft_segments_get_unique_ids():
    """NaNLabelEncoder fitted on all segments must give unique encodings."""
    from pytorch_forecasting.data.encoders import NaNLabelEncoder
    from src.preflight import assert_decoder_boundary  # noqa: F401 (import check)
    segments = ["seg_1", "seg_2", "seg_3", "seg_4"]
    enc = NaNLabelEncoder(add_nan=True).fit(segments)
    encs = [enc.transform([s])[0] for s in segments]
    assert len(set(encs)) == len(segments), "Unseen segments collapsed"


def test_radiation_imputation_does_not_carry_night_zeros_into_day():
    """Nighttime 0s must not be forward-filled into daytime observations."""
    idx = pd.date_range("2024-01-01", periods=10, freq="h")
    df = pd.DataFrame({
        "ALLSKY_SFC_SW_DWN": [0.0, 0.0, np.nan, np.nan, 500.0, np.nan, 600.0, 0.0, 0.0, 0.0],
    }, index=idx)
    night_mask = pd.Series([1, 1, 1, 1, 0, 0, 0, 1, 1, 1], index=idx).astype(bool)

    col = "ALLSKY_SFC_SW_DWN"
    df.loc[night_mask & df[col].isna(), col] = 0.0
    day_series = df[col].where(~night_mask)
    day_filled = day_series.ffill(limit=3)
    df[col] = df[col].where(df[col].notna(), day_filled)

    # Hour 3 was originally NaN (was meant to be daytime, but preceding hour was night=0)
    # Day 4 = 500, so hour 3 should remain NaN, NOT get 0 from hour 2's night zero.
    # Actually: hour 3 has night_mask=1, so it was set to 0 in step 1. Test confirms it's 0, not ffill from 500.
    assert df[col].iloc[3] == 0.0
    # Hour 5 was daytime NaN — must be filled from hour 4's 500
    assert df[col].iloc[5] == 500.0


def test_decoder_boundary_rejects_early_start():
    """assert_decoder_boundary must raise if decoder starts too early."""
    class FakeDS:
        def __init__(self):
            self.index = pd.DataFrame({"time_idx": [100, 101, 102]})
        def __len__(self):
            return 3
    from src.preflight import assert_decoder_boundary
    with pytest.raises(AssertionError, match="decoder starts"):
        assert_decoder_boundary(FakeDS(), min_dec_idx=200, name="test")