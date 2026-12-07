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


def assert_decoder_boundary(ds, min_dec_idx, max_dec_idx=None, name="ds"):
    """Verify TFT dataset's decoder time_idx range respects the boundary."""
    if len(ds) == 0:
        raise ValueError(f"{name}: empty dataset")

    idx_df = ds.index
    col = next((c for c in idx_df.columns
                if "first_prediction" in c.lower() or c == "time_idx"), None)

    if col is not None:
        min_dec = int(idx_df[col].min())
        max_dec = int(idx_df[col].max()) + 23  # worst-case last sample's decoder end
    else:
        # Fallback: sample one batch
        x, _ = ds[0]
        dec = x["decoder_time_idx"]
        min_dec = int(dec.min())
        max_dec = int(dec.max())

    if min_dec < min_dec_idx:
        raise AssertionError(
            f"{name}: decoder starts at {min_dec} < {min_dec_idx}"
        )
    if max_dec_idx is not None and max_dec > max_dec_idx:
        raise AssertionError(
            f"{name}: decoder ends at {max_dec} > {max_dec_idx}"
        )
    print(f"  ✓ {name}: decoder [{min_dec}, {max_dec}] "
          f"(min boundary {min_dec_idx})")


def preflight_dataframe(df, feature_cols, target_col):
    assert_features_present(df, feature_cols)
    assert_target_finite(df[target_col].dropna().values, target_col)