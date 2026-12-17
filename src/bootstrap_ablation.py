"""Paired, gap-aware stationary bootstrap for the A/B/C ablation predictions.

Input is the long-format results/ablation_test_predictions.csv written by
src.run_ablation after adding prediction export. No model training is performed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import RESULTS_DIR

INPUT = RESULTS_DIR / "ablation_test_predictions.csv"
CONFIGS = ["A_Lag_Only", "B_Lag_Weather", "C_Lag_Weather_Physics"]
PAIRS = [("B_minus_A", "B_Lag_Weather", "A_Lag_Only"),
         ("C_minus_B", "C_Lag_Weather_Physics", "B_Lag_Weather"),
         ("C_minus_A", "C_Lag_Weather_Physics", "A_Lag_Only")]
HORIZONS = [1, 6, 24]
BLOCK_LENGTHS = [24, 168]
N_BOOT = 20_000
SEED = 20261217
FAMILYWISE_ALPHA = 0.05
N_COMPARISONS = len(HORIZONS) * len(PAIRS)


def _segment_ends(origin_times: pd.DatetimeIndex) -> np.ndarray:
    """For each row, store the exclusive end of its contiguous hourly segment."""
    n = len(origin_times)
    ends = np.empty(n, dtype=np.int64)
    start = 0
    for i in range(1, n + 1):
        if i == n or origin_times[i] - origin_times[i - 1] != pd.Timedelta(hours=1):
            ends[start:i] = i
            start = i
    return ends


def _stationary_indices(n: int, segment_ends: np.ndarray, mean_block: int,
                        rng: np.random.Generator) -> np.ndarray:
    """Stationary bootstrap indices; block continuation never crosses a time gap."""
    out = np.empty(n, dtype=np.int64)
    filled = 0
    restart_probability = 1.0 / float(mean_block)
    while filled < n:
        start = int(rng.integers(0, n))
        geometric_len = int(rng.geometric(restart_probability))
        available = int(segment_ends[start] - start)
        take = min(geometric_len, available, n - filled)
        out[filled:filled + take] = np.arange(start, start + take, dtype=np.int64)
        filled += take
    return out


def main() -> None:
    if not INPUT.exists():
        raise FileNotFoundError(
            f"Missing {INPUT}. It is created by the modified src.run_ablation.py "
            "when ablation predictions are exported."
        )

    data = pd.read_csv(INPUT, parse_dates=["origin_time", "target_time"])
    required = {"origin_time", "target_time", "horizon_h", "config", "y_true", "y_pred"}
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"Ablation prediction CSV is missing columns: {missing}")

    rng = np.random.default_rng(SEED)
    output = []
    for horizon in HORIZONS:
        part = data[data.horizon_h == horizon].copy()
        if part.empty:
            raise ValueError(f"No prediction rows for horizon {horizon}h")
        wide = part.pivot(index=["origin_time", "target_time"], columns="config", values=["y_true", "y_pred"])
        missing_configs = sorted(set(CONFIGS) - set(part.config.unique()))
        if missing_configs:
            raise ValueError(f"Horizon {horizon}h missing configurations: {missing_configs}")
        wide = wide.sort_index()
        origins = pd.DatetimeIndex(wide.index.get_level_values("origin_time"))
        targets = pd.DatetimeIndex(wide.index.get_level_values("target_time"))
        if origins.has_duplicates:
            raise ValueError(f"Duplicate forecast origins for horizon {horizon}h")
        if not np.all(targets - origins == pd.Timedelta(hours=horizon)):
            raise ValueError(f"Invalid origin/target alignment at horizon {horizon}h")

        y_by_config = {c: wide[("y_true", c)].to_numpy(dtype=float) for c in CONFIGS}
        y_ref = y_by_config[CONFIGS[0]]
        for config in CONFIGS[1:]:
            if not np.allclose(y_ref, y_by_config[config], rtol=0, atol=1e-10):
                raise ValueError(f"Actual targets differ across configs at horizon {horizon}h")
        if not np.all(np.isfinite(y_ref)):
            raise ValueError(f"Non-finite actual target values at horizon {horizon}h")

        squared_errors = {}
        for config in CONFIGS:
            pred = wide[("y_pred", config)].to_numpy(dtype=float)
            if not np.all(np.isfinite(pred)):
                raise ValueError(f"Non-finite predictions for {config}, {horizon}h")
            squared_errors[config] = (y_ref - pred) ** 2

        segment_ends = _segment_ends(origins)
        for mean_block in BLOCK_LENGTHS:
            bootstrap_diffs = {label: np.empty(N_BOOT, dtype=float) for label, _, _ in PAIRS}
            for b in range(N_BOOT):
                sample = _stationary_indices(len(origins), segment_ends, mean_block, rng)
                rmse = {
                    c: 100.0 * np.sqrt(np.mean(squared_errors[c][sample]))
                    for c in CONFIGS
                }
                for label, second, first in PAIRS:
                    bootstrap_diffs[label][b] = rmse[second] - rmse[first]

            for label, second, first in PAIRS:
                point = 100.0 * (
                    np.sqrt(np.mean(squared_errors[second]))
                    - np.sqrt(np.mean(squared_errors[first]))
                )
                draws = bootstrap_diffs[label]
                lo95, hi95 = np.quantile(draws, [0.025, 0.975])
                adjusted_tail = FAMILYWISE_ALPHA / (2.0 * N_COMPARISONS)
                lo_adj, hi_adj = np.quantile(draws, [adjusted_tail, 1.0 - adjusted_tail])
                output.append({
                    "Horizon_h": horizon,
                    "Block_Length_Expected_h": mean_block,
                    "Comparison": label,
                    "Second_Config": second,
                    "First_Config": first,
                    "Observed_Delta_nRMSE_pp": point,
                    "CI95_Lower": lo95,
                    "CI95_Upper": hi95,
                    "Bonferroni_CI_Lower": lo_adj,
                    "Bonferroni_CI_Upper": hi_adj,
                    "Bootstrap_Repetitions": N_BOOT,
                    "Random_Seed": SEED,
                    "N_Test": len(origins),
                })
            print(f"Horizon {horizon}h, expected block {mean_block}h: complete")

    result = pd.DataFrame(output)
    out = RESULTS_DIR / "ablation_bootstrap_summary.csv"
    result.to_csv(out, index=False)
    print(result.to_string(index=False))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
