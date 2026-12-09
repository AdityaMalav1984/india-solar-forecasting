"""Reusable preflight validation."""
import numpy as np
import pandas as pd


def assert_hourly_continuous(df, name="df", allow_gaps=False):
    assert df.index.is_monotonic_increasing, f"{name}: index not monotonic"
    assert not df.index.has_duplicates, f"{name}: duplicate timestamps"
    if len(df) > 1 and not allow_gaps:
        diffs = df.index.to_series().diff().dropna()
        n_gaps = (diffs != pd.Timedelta(hours=1)).sum()
        assert n_gaps == 0, f"{name}: {n_gaps} non-hourly gaps"
    print(f"  ✓ {name}: {len(df)} rows")


def assert_splits_nonempty(tr, va, te):
    assert len(tr) > 0, "Empty training split"
    assert len(va) > 0, "Empty validation split"
    assert len(te) > 0, "Empty test split"
    print(f"  ✓ Splits: train={len(tr)}, val={len(va)}, test={len(te)}")


def assert_features_present(df, features, name="df"):
    missing = [f for f in features if f not in df.columns]
    assert not missing, f"{name}: missing features {missing}"
    print(f"  ✓ {name}: {len(features)} features present")


def assert_target_finite(y, name="target"):
    y = np.asarray(y, dtype=float)
    assert np.isfinite(y).all(), f"{name}: {(~np.isfinite(y)).sum()} non-finite"
    print(f"  ✓ {name}: {len(y)} finite values")


def assert_no_future_proxy_leak(known_features):
    forbidden = {"solar_cap_proxy", "solar_ngi", "solar_mw"}
    leaked = forbidden & set(known_features)
    assert not leaked, f"Future proxy leak: {leaked}"
    print(f"  ✓ No future proxy leak (excluded: {forbidden})")


def assert_identical_ablation(per_config_dfs):
    if len(per_config_dfs) < 2:
        return
    ref = per_config_dfs[0]
    for i, d in enumerate(per_config_dfs[1:], 1):
        assert d.index.equals(ref.index), f"Ablation config {i}: index mismatch"
        assert np.allclose(d["y_true"].values, ref["y_true"].values, equal_nan=True), \
            f"Ablation config {i}: target mismatch"
    print(f"  ✓ Ablation: {len(per_config_dfs)} configs share rows/targets")


def assert_decoder_boundary(ds, min_dec_idx=None, max_dec_idx=None,
                            expected_decoder_len=24, name="dataset"):
    """Verify TFT decoder time boundaries via PyTorch Forecasting's decoded_index."""
    if len(ds) == 0:
        raise ValueError(f"{name}: dataset contains zero sequences")

    decoded = ds.decoded_index
    required_columns = {"time_idx_first_prediction", "time_idx_last"}
    missing = required_columns - set(decoded.columns)
    if missing:
        raise ValueError(f"{name}: decoded_index missing columns {missing}")

    first_prediction = decoded["time_idx_first_prediction"].to_numpy(dtype=int)
    last_idx = decoded["time_idx_last"].to_numpy(dtype=int)

    decoder_len = last_idx - first_prediction + 1
    if not (decoder_len == expected_decoder_len).all():
        raise ValueError(
            f"{name}: expected decoder length {expected_decoder_len}, "
            f"got {sorted(set(decoder_len.tolist()))}"
        )

    if min_dec_idx is not None and first_prediction.min() < min_dec_idx:
        raise AssertionError(
            f"{name}: decoder starts at {int(first_prediction.min())} "
            f"(min boundary {min_dec_idx})"
        )
    if max_dec_idx is not None and last_idx.max() > max_dec_idx:
        raise AssertionError(
            f"{name}: decoder ends at {int(last_idx.max())} "
            f"(max boundary {max_dec_idx})"
        )

    print(f"  ✓ {name}: decoder [{int(first_prediction.min())}, {int(last_idx.max())}] "
          f"(bounds: [{min_dec_idx}, {max_dec_idx if max_dec_idx is not None else '∞'}])")


def preflight_dataframe(df, feature_cols, target_col):
    assert_features_present(df, feature_cols)
    assert_target_finite(df[target_col].dropna().values, target_col)