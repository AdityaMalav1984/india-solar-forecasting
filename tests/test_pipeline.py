"""Integration tests using production functions and real TFT dataset construction."""
import numpy as np
import pandas as pd
import pytest

from src.align_datasets import (
    resolve_duplicate_timestamps, upsample_weather_to_15min,
    resample_to_hourly, detect_source_frequency_minutes,
)
from src.engineer_features import impute_radiation_daylight_safe
from src.targets import (
    make_origin_aligned_ngi_target, normalize_generation_mw_to_ngi,
)
from src.preflight import (
    assert_decoder_boundary, assert_no_future_proxy_leak,
    assert_splits_nonempty,
)


# ---------- Duplicates ----------

def test_duplicate_identical():
    idx = pd.DatetimeIndex(["2024-01-01 00:00", "2024-01-01 00:00"])
    df = pd.DataFrame({"solar_mw": [100.0, 100.0]}, index=idx)
    out = resolve_duplicate_timestamps(df, "test")
    assert len(out) == 1 and out["solar_mw"].iloc[0] == 100.0


def test_duplicate_complementary_nan():
    idx = pd.DatetimeIndex(["2024-01-01 00:00", "2024-01-01 00:00"])
    df = pd.DataFrame({"solar_mw": [100.0, np.nan],
                       "wind_mw": [np.nan, 50.0]}, index=idx)
    out = resolve_duplicate_timestamps(df, "test")
    assert len(out) == 1
    assert out["solar_mw"].iloc[0] == 100.0
    assert out["wind_mw"].iloc[0] == 50.0


def test_duplicate_conflict_raises():
    idx = pd.DatetimeIndex(["2024-01-01 00:00", "2024-01-01 00:00"])
    df = pd.DataFrame({"solar_mw": [100.0, 200.0]}, index=idx)
    with pytest.raises(ValueError, match="conflicting"):
        resolve_duplicate_timestamps(df, "test")


# ---------- Weather upsampling ----------

def test_upsample_weather_15min_bound():
    from src.config import MAX_WEATHER_GAP_HOURS
    idx = pd.DatetimeIndex(
        ["2024-01-01 00:00", "2024-01-01 05:00"], tz="Asia/Kolkata"
    )
    s = pd.DataFrame({"val": [100.0, 200.0]}, index=idx)
    out = upsample_weather_to_15min(s)
    limit = MAX_WEATHER_GAP_HOURS * 4
    assert out["val"].loc["2024-01-01 01:00+05:30"] == 100.0
    # 13th bin after last observed → NaN
    beyond = pd.Timestamp("2024-01-01 03:15", tz="Asia/Kolkata")
    if (beyond - pd.Timestamp("2024-01-01 00:00", tz="Asia/Kolkata")).total_seconds() / 900 > limit:
        assert pd.isna(out["val"].loc[beyond])


# ---------- Radiation imputation ----------

def test_radiation_first_daylight_nan_not_filled_from_night():
    idx = pd.date_range("2024-01-01", periods=8, freq="h")
    radiation = pd.Series(
        [0.0, 0.0, np.nan, 500.0, np.nan, np.nan, np.nan, np.nan],
        index=idx,
    )
    night = pd.Series(
        [True, True, False, False, False, False, False, False], index=idx,
    )
    out = impute_radiation_daylight_safe(radiation, night, max_gap_hours=3)
    assert out.iloc[0] == 0.0
    assert out.iloc[1] == 0.0
    assert pd.isna(out.iloc[2])  # cannot inherit night zero
    assert out.iloc[4] == 500.0
    assert out.iloc[5] == 500.0
    assert out.iloc[6] == 500.0


# ---------- NGI consistency ----------

def test_ngi_origin_alignment_varying_capacity():
    idx = pd.date_range("2024-01-01", periods=60, freq="h")
    df = pd.DataFrame({
        "solar_mw": np.arange(1.0, 61.0),
        "solar_cap_proxy": np.linspace(100.0, 200.0, 60),
    }, index=idx)
    for h in (1, 6, 24):
        y = make_origin_aligned_ngi_target(df["solar_mw"], df["solar_cap_proxy"], h)
        for t in (5, 10, 30):
            expected = normalize_generation_mw_to_ngi(
                np.array([df["solar_mw"].iloc[t + h]]),
                np.array([df["solar_cap_proxy"].iloc[t]]),
            )[0]
            assert abs(y.iloc[t] - expected) < 1e-9


# ---------- Preflight ----------

def test_proxy_leak_rejected():
    with pytest.raises(AssertionError, match="Future proxy leak"):
        assert_no_future_proxy_leak(["solar_cap_proxy", "T2M"])
    assert_no_future_proxy_leak(["T2M", "SZA"])


def test_splits_nonempty_fail():
    with pytest.raises(AssertionError, match="Empty training"):
        assert_splits_nonempty(pd.DataFrame(), pd.DataFrame({"a": [1]}),
                               pd.DataFrame({"a": [1]}))


# ---------- Decoder boundary (fake dataset) ----------

class _FakeDS:
    def __init__(self, first, last):
        self.decoded_index = pd.DataFrame({
            "time_idx_first_prediction": first,
            "time_idx_last": last,
        })
    def __len__(self):
        return len(self.decoded_index)


def test_decoder_boundary_valid():
    assert_decoder_boundary(
        _FakeDS([100, 200], [123, 223]),
        min_dec_idx=100, max_dec_idx=223, expected_decoder_len=24, name="ok",
    )


def test_decoder_boundary_before_start():
    with pytest.raises(AssertionError, match="decoder starts"):
        assert_decoder_boundary(
            _FakeDS([50], [73]),
            min_dec_idx=100, expected_decoder_len=24, name="bad",
        )


def test_decoder_boundary_after_end():
    with pytest.raises(AssertionError, match="decoder ends"):
        assert_decoder_boundary(
            _FakeDS([100], [123]),
            max_dec_idx=110, expected_decoder_len=24, name="bad",
        )


def test_decoder_boundary_wrong_length():
    with pytest.raises(ValueError, match="expected decoder length"):
        assert_decoder_boundary(
            _FakeDS([100], [105]),
            expected_decoder_len=24, name="bad",
        )


def test_decoder_boundary_empty():
    with pytest.raises(ValueError, match="zero sequences"):
        assert_decoder_boundary(_FakeDS([], []), name="empty")


# ---------- Real TFT dataset with unseen segments ----------

def test_tft_real_dataset_segments():
    from pytorch_forecasting import TimeSeriesDataSet
    from pytorch_forecasting.data.encoders import NaNLabelEncoder

    rows = []
    for seg, start in [("seg_A", 0), ("seg_B", 200), ("seg_C", 400)]:
        for t in range(120):
            rows.append({
                "time_idx": start + t,
                "group_id": seg,
                "solar_mw": 50.0 + (t % 10),
                "feature": float(t),
            })
    df = pd.DataFrame(rows).sort_values("time_idx").reset_index(drop=True)

    enc = NaNLabelEncoder(add_nan=True).fit(df["group_id"].unique())

    train_df = df[df.group_id == "seg_A"].copy()
    val_df = df[df.time_idx <= 320].copy()
    test_df = df.copy()

    train_ds = TimeSeriesDataSet(
        train_df, time_idx="time_idx", target="solar_mw", group_ids=["group_id"],
        min_encoder_length=24, max_encoder_length=24,
        min_prediction_length=6, max_prediction_length=6,
        time_varying_known_reals=["time_idx"],
        time_varying_unknown_reals=["solar_mw", "feature"],
        categorical_encoders={"__group_id__group_id": enc},
        add_relative_time_idx=True, add_target_scales=True, add_encoder_length=True,
    )
    val_ds = TimeSeriesDataSet.from_dataset(
        train_ds, val_df, predict=False, stop_randomization=True,
        min_prediction_idx=120,
    )
    test_ds = TimeSeriesDataSet.from_dataset(
        train_ds, test_df, predict=False, stop_randomization=True,
        min_prediction_idx=320,
    )

    assert len(val_ds) > 0
    assert len(test_ds) > 0
    assert "seg_B" in val_ds.groups
    assert "seg_C" in test_ds.groups
    # No collapse: each segment gets a distinct encoding
    enc_vals = enc.transform(df["group_id"].unique())
    assert len(set(enc_vals)) == len(df["group_id"].unique())


# ---------- Hourly resampling & outage ----------

def test_resample_10s():
    idx = pd.date_range("2024-01-01", periods=360, freq="10s")
    df = pd.DataFrame({"solar_mw": 100.0}, index=idx)
    freq = detect_source_frequency_minutes(df)
    out = resample_to_hourly(df, freq)
    assert out["solar_mw"].notna().sum() == 1


def test_resample_5min():
    idx = pd.date_range("2024-01-01", periods=12, freq="5min")
    df = pd.DataFrame({"solar_mw": np.arange(12.0)}, index=idx)
    freq = detect_source_frequency_minutes(df)
    out = resample_to_hourly(df, freq)
    assert out["solar_mw"].notna().sum() == 1


def test_resample_hourly_passthrough():
    idx = pd.date_range("2024-01-01", periods=10, freq="h")
    df = pd.DataFrame({"solar_mw": np.arange(10.0)}, index=idx)
    freq = detect_source_frequency_minutes(df)
    assert freq >= 45
    out = resample_to_hourly(df, freq)
    assert out["solar_mw"].notna().sum() == 10


def test_resample_outage_preserved():
    """Sub-hourly with 4-hour gap → coverage fails, hours remain NaN."""
    idx = list(pd.date_range("2024-01-01 00:00", periods=12, freq="5min")) + \
          list(pd.date_range("2024-01-01 05:00", periods=12, freq="5min"))
    df = pd.DataFrame({"solar_mw": np.arange(len(idx), dtype=float)},
                      index=pd.DatetimeIndex(idx))
    freq = detect_source_frequency_minutes(df)
    out = resample_to_hourly(df, freq)
    # Hour 1 (01:00), 2, 3, 4 have zero sub-hourly data → NaN
    assert pd.isna(out["solar_mw"].loc["2024-01-01 02:00"])