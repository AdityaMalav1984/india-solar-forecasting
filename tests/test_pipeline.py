"""Integration tests using production functions and real TFT dataset construction."""
import numpy as np
import pandas as pd
import pytest

from src.align_datasets import (
    resolve_duplicate_timestamps, upsample_weather_to_15min,
    resample_to_hourly, detect_source_frequency_minutes,
)
from src.engineer_features import impute_radiation_daylight_safe
from src.evaluate import compute_metrics, compute_quantile_metrics
from src.targets import (
    make_origin_aligned_ngi_target, normalize_generation_mw_to_ngi,
)
from src.preflight import (
    assert_decoder_boundary, assert_no_future_proxy_leak,
    assert_splits_nonempty, assert_hourly_continuous,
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
    # NASA hourly UTC → :30 IST after conversion
    idx = pd.DatetimeIndex(
        ["2024-01-01 00:30", "2024-01-01 05:30"], tz="Asia/Kolkata"
    )
    s = pd.DataFrame({"val": [100.0, 200.0]}, index=idx)
    out = upsample_weather_to_15min(s)
    limit = MAX_WEATHER_GAP_HOURS * 4
    # First in-gap bin filled
    assert out["val"].loc["2024-01-01 01:00+05:30"] == 100.0
    # Beyond limit → NaN (13th bin = 03:45 IST when limit=12)
    assert pd.isna(out["val"].loc["2024-01-01 03:45+05:30"])


def test_upsample_weather_rejects_non_30min_tz():
    idx = pd.DatetimeIndex(["2024-01-01 00:00"], tz="Asia/Kolkata")
    s = pd.DataFrame({"val": [100.0]}, index=idx)
    with pytest.raises(ValueError, match=":30 IST"):
        upsample_weather_to_15min(s)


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
    assert pd.isna(out.iloc[7])  # 4th step beyond ffill limit=3 → NaN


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


def test_ngi_rejects_invalid_capacity():
    with pytest.raises(ValueError, match="positive"):
        normalize_generation_mw_to_ngi(np.array([1.0]), np.array([0.0]))
    with pytest.raises(ValueError, match="positive"):
        normalize_generation_mw_to_ngi(np.array([1.0]), np.array([-5.0]))
    with pytest.raises(ValueError, match="infinite"):
        normalize_generation_mw_to_ngi(np.array([np.inf]), np.array([100.0]))


def test_ngi_rejects_nonpositive_horizon():
    df = pd.Series([1.0, 2.0, 3.0])
    cap = pd.Series([10.0, 10.0, 10.0])
    with pytest.raises(ValueError, match="positive integer"):
        make_origin_aligned_ngi_target(df, cap, 0)
    with pytest.raises(ValueError, match="positive integer"):
        make_origin_aligned_ngi_target(df, cap, -1)


# ---------- Metrics (restored) ----------

def test_metrics_reject_empty():
    with pytest.raises(ValueError, match="Empty"):
        compute_metrics([], [])


def test_metrics_reject_nan():
    with pytest.raises(ValueError, match="Non-finite"):
        compute_metrics([1.0, np.nan, 3.0], [1.0, 2.0, 3.0])


def test_metrics_rre_consecutive_only():
    idx = pd.DatetimeIndex([
        "2024-01-01 00:00", "2024-01-01 01:00", "2024-01-01 02:00",
        "2024-01-01 03:00", "2024-01-01 05:00",  # gap at 04:00
    ])
    y_true = np.array([0.1, 0.2, 0.3, 0.4, 0.9])
    y_pred = np.array([0.1, 0.2, 0.35, 0.4, 0.95])
    m = compute_metrics(y_true, y_pred, index=idx)
    assert abs(m["RRE"] - 0.033333) < 1e-4


def test_quantile_metrics_validation():
    with pytest.raises(ValueError, match="length mismatch"):
        compute_quantile_metrics([1, 2, 3], [1, 2], [1, 2, 3], [1, 2, 3])
    with pytest.raises(ValueError, match="Non-finite"):
        compute_quantile_metrics([1, np.nan], [1, 2], [1, 2], [1, 2])


# ---------- Preflight ----------

def test_hourly_continuity_fail_gap():
    idx = list(pd.date_range("2024-01-01", periods=10, freq="h")) + \
          list(pd.date_range("2024-01-02", periods=10, freq="h"))
    df = pd.DataFrame({"x": range(20)}, index=idx)
    with pytest.raises(AssertionError, match="non-hourly"):
        assert_hourly_continuous(df)


def test_proxy_leak_rejected():
    with pytest.raises(AssertionError, match="Future proxy leak"):
        assert_no_future_proxy_leak(["solar_cap_proxy", "T2M"])
    assert_no_future_proxy_leak(["T2M", "SZA"])


def test_splits_nonempty_fail():
    with pytest.raises(AssertionError, match="Empty training"):
        assert_splits_nonempty(pd.DataFrame(), pd.DataFrame({"a": [1]}),
                               pd.DataFrame({"a": [1]}))


# ---------- Decoder boundary ----------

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

    ENC, PRED = 72, 24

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
        min_encoder_length=ENC, max_encoder_length=ENC,
        min_prediction_length=PRED, max_prediction_length=PRED,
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

    # Use decoded_index for group ID verification (PyTorch Forecasting 1.0.0 API)
    val_groups = set(val_ds.decoded_index["group_id"].astype(str))
    test_groups = set(test_ds.decoded_index["group_id"].astype(str))
    assert "seg_B" in val_groups
    assert "seg_C" in test_groups

    assert_decoder_boundary(val_ds, min_dec_idx=120, max_dec_idx=320,
                            expected_decoder_len=PRED, name="val_ds")
    assert_decoder_boundary(test_ds, min_dec_idx=320, max_dec_idx=519,
                            expected_decoder_len=PRED, name="test_ds")

    enc_vals = enc.transform(df["group_id"].unique())
    assert len(set(enc_vals)) == len(df["group_id"].unique())


# ---------- Hourly resampling ----------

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
    idx = list(pd.date_range("2024-01-01 00:00", periods=12, freq="5min")) + \
          list(pd.date_range("2024-01-01 05:00", periods=12, freq="5min"))
    df = pd.DataFrame({"solar_mw": np.arange(len(idx), dtype=float)},
                      index=pd.DatetimeIndex(idx))
    freq = detect_source_frequency_minutes(df)
    out = resample_to_hourly(df, freq)
    # All affected hours should be NaN
    for hour in (1, 2, 3, 4):
        key = f"2024-01-01 {hour:02d}:00"
        assert pd.isna(out["solar_mw"].loc[key]), f"{key} should be NaN"
    # Hours with data should be present
    assert pd.notna(out["solar_mw"].loc["2024-01-01 00:00"])
    assert pd.notna(out["solar_mw"].loc["2024-01-01 05:00"])


def test_hourly_misaligned_raises():
    """Non-hour-aligned timestamps in hourly source must raise, not silently drop."""
    idx = pd.DatetimeIndex([
        "2024-01-01 00:00", "2024-01-01 01:00", "2024-01-01 02:00",
        "2024-01-01 10:00", "2024-01-01 10:30",
    ])
    df = pd.DataFrame({"solar_mw": np.arange(5, dtype=float)}, index=idx)
    freq = detect_source_frequency_minutes(df)
    assert freq >= 45  # median of [60, 60, 480, 30] = 60
    with pytest.raises(ValueError, match="not aligned to exact hour"):
        resample_to_hourly(df, freq)