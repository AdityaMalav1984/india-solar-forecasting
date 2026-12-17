"""Compare LightGBM and TFT using exact shared solar-NGI forecast keys.

Run from repository root after baseline and TFT prediction exports exist:
    python -m src.compare_matched_tft

Outputs:
    results/matched_lgbm_tft_metrics_by_seed.csv
    results/matched_lgbm_tft_summary.csv
    results/matched_lgbm_tft_predictions.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import RESULTS_DIR
from src.evaluate import compute_metrics, compute_quantile_metrics

LGB_FILE = RESULTS_DIR / "baseline_test_predictions.csv"
TFT_FILE = RESULTS_DIR / "tft_test_predictions.csv"
KEYS = ["origin_time", "target_time"]


def main() -> None:
    for path in (LGB_FILE, TFT_FILE):
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. Export both prediction files first.")

    lgb = pd.read_csv(LGB_FILE, parse_dates=KEYS)
    tft = pd.read_csv(TFT_FILE, parse_dates=KEYS)

    required_lgb = {"Target", "Horizon_h", "y_true", "pred_lgbm", *KEYS}
    required_tft = {"horizon_h", "seed", "y_true", "p50_tft", "p10_tft", "p90_tft", *KEYS}
    if not required_lgb.issubset(lgb.columns):
        raise ValueError(f"LightGBM export missing columns: {sorted(required_lgb - set(lgb.columns))}")
    if not required_tft.issubset(tft.columns):
        raise ValueError(f"TFT export missing columns: {sorted(required_tft - set(tft.columns))}")

    lgb = lgb[lgb["Target"].astype(str).eq("solar_ngi")].copy()
    key_lgb = KEYS + ["Horizon_h"]
    key_tft = KEYS + ["horizon_h", "seed"]
    if lgb.duplicated(key_lgb).any():
        raise ValueError("LightGBM solar export has duplicate origin/target/horizon rows.")
    if tft.duplicated(key_tft).any():
        raise ValueError("TFT export has duplicate origin/target/horizon/seed rows.")

    rows: list[dict] = []
    matched_frames: list[pd.DataFrame] = []
    for (horizon, seed), tft_group in tft.groupby(["horizon_h", "seed"], sort=True):
        horizon = int(horizon)
        seed = int(seed)
        lgb_group = lgb[lgb["Horizon_h"].astype(int).eq(horizon)].copy()
        matched = lgb_group.merge(
            tft_group,
            left_on=KEYS,
            right_on=KEYS,
            how="inner",
            suffixes=("_lgb", "_tft"),
            validate="one_to_one",
        ).sort_values("origin_time").reset_index(drop=True)
        if matched.empty:
            raise ValueError(f"No matched rows for horizon={horizon}, seed={seed}.")
        matched["TFT_Seed"] = seed

        y_lgb = matched["y_true_lgb"].to_numpy(dtype=float)
        y_tft = matched["y_true_tft"].to_numpy(dtype=float)
        if not np.allclose(y_lgb, y_tft, rtol=0.0, atol=1e-8):
            max_diff = float(np.max(np.abs(y_lgb - y_tft)))
            raise ValueError(
                f"Actual NGI targets differ for h={horizon}, seed={seed}; max abs diff={max_diff:.3g}. "
                "Do not compare until target construction is reconciled."
            )

        expected = pd.to_datetime(matched["target_time"]) - pd.to_datetime(matched["origin_time"])
        if not (expected == pd.Timedelta(hours=horizon)).all():
            raise ValueError(f"Incorrect forecast horizon in matched h={horizon} rows.")

        y = y_lgb
        time_index = pd.DatetimeIndex(matched["origin_time"])
        for model_name, prediction_col in (("LightGBM", "pred_lgbm"), ("TFT_P50", "p50_tft")):
            pred = matched[prediction_col].to_numpy(dtype=float)
            metric = compute_metrics(y, pred, norm_factor=1.0, index=time_index)
            quantile_metric = (
                compute_quantile_metrics(
                    y,
                    matched["p10_tft"].to_numpy(dtype=float),
                    matched["p50_tft"].to_numpy(dtype=float),
                    matched["p90_tft"].to_numpy(dtype=float),
                )
                if model_name == "TFT_P50" else {}
            )
            rows.append({
                "Horizon_h": horizon,
                "TFT_Seed": seed,
                "Model": model_name,
                "N_matched": len(matched),
                "N_LightGBM_full": len(lgb_group),
                "N_TFT_full": len(tft_group),
                "Matched_pct_of_LightGBM": round(100 * len(matched) / len(lgb_group), 2),
                "Matched_pct_of_TFT": round(100 * len(matched) / len(tft_group), 2),
                **metric,
                **quantile_metric,
            })

        keep_cols = [
            "origin_time", "target_time", "Horizon_h", "TFT_Seed", "y_true_lgb",
            "pred_lgbm", "p10_tft", "p50_tft", "p90_tft",
        ]
        matched_out = matched[keep_cols].rename(columns={"y_true_lgb": "y_true"})
        matched_frames.append(matched_out)
        print(
            f"h={horizon:2d} seed={seed}: matched N={len(matched):,} "
            f"({100 * len(matched) / len(lgb_group):.1f}% of LightGBM rows; "
            f"{100 * len(matched) / len(tft_group):.1f}% of TFT rows)"
        )

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(RESULTS_DIR / "matched_lgbm_tft_metrics_by_seed.csv", index=False)

    summary_rows: list[dict] = []
    for horizon, group in per_seed.groupby("Horizon_h", sort=True):
        lgb_rows = group[group["Model"] == "LightGBM"]
        tft_rows = group[group["Model"] == "TFT_P50"]
        if lgb_rows.empty or tft_rows.empty:
            continue
        # LightGBM is evaluated repeatedly only because each seed has a
        # different matched subset. Report mean/std across those matched subsets.
        for model_name, subset in (("LightGBM", lgb_rows), ("TFT_P50", tft_rows)):
            for metric_name in (
                "RMSE", "MAE", "nRMSE_%", "RRE", "R2",
                "Pinball_Loss", "PICP_80_%", "MPIW", "Quantile_Crossing_%",
            ):
                values = subset[metric_name].dropna().astype(float)
                summary_rows.append({
                    "Horizon_h": int(horizon),
                    "Model": model_name,
                    "Metric": metric_name,
                    "Mean_across_seed_matched_sets": float(values.mean()) if len(values) else np.nan,
                    "SD_across_seed_matched_sets": float(values.std(ddof=1)) if len(values) > 1 else np.nan,
                    "N_matched_mean": float(subset["N_matched"].mean()),
                    "N_seeds": int(subset["TFT_Seed"].nunique()),
                })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(RESULTS_DIR / "matched_lgbm_tft_summary.csv", index=False)
    pd.concat(matched_frames, ignore_index=True).to_csv(
        RESULTS_DIR / "matched_lgbm_tft_predictions.csv", index=False
    )

    print("\nPer-seed matched metrics:")
    print(per_seed.to_string(index=False))
    print("\nSaved:")
    print(f"  {RESULTS_DIR / 'matched_lgbm_tft_metrics_by_seed.csv'}")
    print(f"  {RESULTS_DIR / 'matched_lgbm_tft_summary.csv'}")
    print(f"  {RESULTS_DIR / 'matched_lgbm_tft_predictions.csv'}")


if __name__ == "__main__":
    main()
