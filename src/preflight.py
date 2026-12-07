"""Reusable preflight validation for the pipeline."""
import numpy as np
import pandas as pd
from src.config import TRAIN_END, VAL_END


def assert_hourly_continuous(df, name="df"):
    """Ensures index is unique, monotonic, and strictly hourly."""
    assert df.index.is_monotonic_increasing, f"{name}: index not monotonic"
    assert not df.index.has_duplicates, f"{name}: duplicate timestamps"
    if len(df) > 1:
        diffs = df.index.to_series().diff().dropna()
        assert (diffs == pd.Timedelta(hours=1)).all(), \
            f"{name}: non-hourly gaps ({((diffs != pd.Timedelta(hours=1)).sum())})"
    print(f"  ✓ {name}: {len(df)} rows, continuous hourly")


def assert_splits_nonempty(tr, va, te):
    assert len(tr) > 0, "Empty training split"
    assert len(va) > 0, "Empty validation split"
    assert len(te) > 0, "Empty test split"
    print(f"  ✓ Splits nonempty: train={len(tr)}, val={len(va)}, test={len(te)}")


def assert_target_finite(y, name="target"):
    y = np.asarray(y, dtype=float)
    assert np.all(np.isfinite(y)), f"{name}: non-finite values"
    print(f"  ✓ {name}: all finite ({len(y)} values)")


def assert_features_present(df, features, name="df"):
    missing = [f for f in features if f not in df.columns]
    assert not missing, f"{name}: missing features {missing}"
    print(f"  ✓ {name}: {len(features)} features present")


def assert_tft_sequences(decoder_time_idx, encoder_len=72, pred_len=24):
    """Confirms decoder windows are contiguous."""
    for i in range(pred_len):
        if i == 0:
            continue
        diff = decoder_time_idx[:, i] - decoder_time_idx[:, i - 1]
        assert (diff == 1).all(), f"Non-contiguous decoder at step {i}"
    print(f"  ✓ TFT: decoder windows contiguous across {pred_len} steps")


def assert_identical_rows(dfs, name="ablation"):
    """Ablation configs must share identical timestamps and targets."""
    if len(dfs) < 2:
        return
    ref_idx = dfs[0].index
    for i, d in enumerate(dfs[1:], 1):
        assert d.index.equals(ref_idx), f"{name} config {i}: index mismatch"
        assert np.allclose(d["y_true"].values, dfs[0]["y_true"].values), \
            f"{name} config {i}: target mismatch"
    print(f"  ✓ {name}: {len(dfs)} configs share identical rows/targets")


def preflight_data(df, feature_cols, target_col="solar_ngi"):
    assert_hourly_continuous(df, "model_ready")
    assert_features_present(df, feature_cols)
    assert_target_finite(df[target_col].dropna().values, target_col)