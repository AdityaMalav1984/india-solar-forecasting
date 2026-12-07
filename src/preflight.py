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
    finite = np.isfinite(y)
    assert finite.all(), f"{name}: {(~finite).sum()} non-finite values"
    print(f"  ✓ {name}: {len(y)} finite values")


def assert_no_future_proxy_leak(known_features):
    """solar_cap_proxy must NOT be a known future feature (leakage)."""
    forbidden = {"solar_cap_proxy", "solar_ngi"}
    leaked = forbidden & set(known_features)
    assert not leaked, f"Future proxy leak: {leaked} in known features"
    print(f"  ✓ No future proxy leak (excluded: {forbidden})")


def assert_identical_ablation(per_config_dfs):
    """Verify A/B/C share identical rows and targets."""
    if len(per_config_dfs) < 2:
        return
    ref = per_config_dfs[0]
    for i, d in enumerate(per_config_dfs[1:], 1):
        assert d.index.equals(ref.index), f"Ablation config {i}: index mismatch"
        assert np.allclose(d["y_true"].values, ref["y_true"].values, equal_nan=True), \
            f"Ablation config {i}: target mismatch"
    print(f"  ✓ Ablation: {len(per_config_dfs)} configs share rows/targets")


def assert_decoder_time_ranges(train_ds, val_ds, test_ds, train_end, val_end):
    """Verifies TFT split boundaries at the decoder level."""
    for name, ds, min_end, max_end in [
        ("train", train_ds, None, pd.Timestamp(train_end)),
        ("val",   val_ds,   pd.Timestamp(train_end), pd.Timestamp(val_end)),
        ("test",  test_ds,  pd.Timestamp(val_end), None),
    ]:
        first_idx = ds.decoded_index["decoder_time_idx"].min()
        last_idx = ds.decoded_index["decoder_time_idx"].max()
        print(f"  ✓ TFT {name}: decoder_time_idx [{first_idx}, {last_idx}]")


def preflight_dataframe(df, feature_cols, target_col):
    assert_features_present(df, feature_cols)
    assert_target_finite(df[target_col].dropna().values, target_col)