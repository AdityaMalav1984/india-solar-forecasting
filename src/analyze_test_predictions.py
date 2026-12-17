"""Recompute overall and seasonal metrics from baseline_test_predictions.csv."""
from __future__ import annotations

import pandas as pd

from src.config import RESULTS_DIR
from src.evaluate import evaluate_by_regime

PREDICTION_FILE = RESULTS_DIR / "baseline_test_predictions.csv"
PREDICTION_COLUMNS = {
    "LightGBM": "pred_lgbm",
    "Persistence": "pred_persistence",
    "Seasonal_Naive": "pred_seasonal_naive",
}


def main() -> None:
    if not PREDICTION_FILE.exists():
        raise FileNotFoundError(
            f"{PREDICTION_FILE} not found. First run: "
            "python -m src.export_baseline_predictions"
        )

    df = pd.read_csv(PREDICTION_FILE, parse_dates=["origin_time", "target_time"])
    required = {
        "origin_time", "target_time", "Target", "Horizon_h", "target_season",
        "y_true", "pred_lgbm", "pred_persistence", "pred_seasonal_naive", "norm_factor",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Prediction CSV is missing columns: {missing}")

    rows = []
    for (target, horizon), group in df.groupby(["Target", "Horizon_h"], sort=True):
        group = group.sort_values("origin_time").reset_index(drop=True)
        if group["origin_time"].duplicated().any():
            raise ValueError(f"Duplicate forecast origins in {target} {horizon}h")
        y_true = group["y_true"].to_numpy(dtype=float)
        seasons = group["target_season"].to_numpy(dtype=int)
        origin_index = pd.DatetimeIndex(group["origin_time"])
        norm = float(group["norm_factor"].iloc[0])
        if group["norm_factor"].nunique(dropna=False) != 1:
            raise ValueError(f"Inconsistent normalization factor in {target} {horizon}h")

        for model_name, pred_col in PREDICTION_COLUMNS.items():
            y_pred = group[pred_col].to_numpy(dtype=float)
            # Match the original LightGBM skill-score reference: nighttime-corrected persistence.
            skill_reference = (
                group["pred_persistence"].to_numpy(dtype=float)
                if model_name == "LightGBM" else None
            )
            metrics = evaluate_by_regime(
                y_true=y_true,
                y_pred=y_pred,
                seasons=seasons,
                y_persist=skill_reference,
                norm_factor=norm,
                index=origin_index,
            )
            metrics["Model"] = model_name
            metrics["Target"] = target
            metrics["Horizon_h"] = int(horizon)
            rows.append(metrics)

    result = pd.concat(rows, ignore_index=True)
    ordered = ["Target", "Horizon_h", "Model", "Regime", "N", "RMSE", "MAE",
               "nRMSE_%", "RRE", "Skill_Score", "R2"]
    result = result[ordered]
    out_path = RESULTS_DIR / "seasonal_error_decomposition.csv"
    result.to_csv(out_path, index=False)

    overall = result[result["Regime"] == "Overall"]
    overall.to_csv(RESULTS_DIR / "baseline_metrics_from_export.csv", index=False)
    print(result.to_string(index=False))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
