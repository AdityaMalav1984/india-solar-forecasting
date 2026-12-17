"""Retrain the repository TFT configuration and export timestamp-level forecasts.

This deliberately calls the existing src.train_tft training functions so that
architecture, features, split boundaries, seed list, and evaluation logic stay
consistent with the repository's current implementation.

Run from the repository root:
    python -m src.train_tft_matched

Outputs:
    models/tft_matched/tft_seed*.ckpt
    results/tft_test_predictions.csv
    results/tft_run_metrics.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import src.train_tft as core
from src.config import MODELS_DIR, PROCESSED_DIR, RESULTS_DIR, TRAIN_END
from src.targets import normalize_generation_mw_to_ngi


CHECKPOINT_DIR = MODELS_DIR / "tft_matched"
PREDICTION_OUT = RESULTS_DIR / "tft_test_predictions.csv"
METRICS_OUT = RESULTS_DIR / "tft_run_metrics.csv"


def _to_numpy(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _export_seed_predictions(model, test_loader, df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Return one forecast per seed, forecast origin, and horizon."""
    quantile_result = model.predict(test_loader, mode="quantiles", return_y=True)
    raw_result = model.predict(test_loader, mode="raw", return_x=True)

    q_scaled = _to_numpy(quantile_result.output)
    y_scaled = _to_numpy(quantile_result.y[0])
    decoder_idx = _to_numpy(raw_result.x["decoder_time_idx"]).astype(np.int64)

    expected_len = int(core.PRED_LEN)
    expected_quantiles = len(core.QUANTILES)
    if decoder_idx.ndim != 2 or decoder_idx.shape[1] != expected_len:
        raise ValueError(
            f"Unexpected decoder indices {decoder_idx.shape}; expected (*,{expected_len})."
        )
    if q_scaled.shape != (decoder_idx.shape[0], expected_len, expected_quantiles):
        raise ValueError(
            f"Quantile output shape {q_scaled.shape} does not match decoder indices "
            f"{decoder_idx.shape} and {expected_quantiles} quantiles."
        )
    if y_scaled.shape != decoder_idx.shape:
        raise ValueError(f"Actual target shape {y_scaled.shape} != {decoder_idx.shape}.")

    train_mask = df["timestamp"] <= pd.Timestamp(TRAIN_END)
    target_mean = float(df.loc[train_mask, "solar_mw"].mean())
    target_std = float(df.loc[train_mask, "solar_mw"].std())
    if not np.isfinite(target_std) or target_std <= 0:
        raise ValueError(f"Invalid train-only solar standard deviation: {target_std}")

    q_mw = q_scaled * target_std + target_mean
    y_mw = y_scaled * target_std + target_mean

    lookup = df.set_index("time_idx").copy()
    if not lookup.index.is_unique:
        raise ValueError("time_idx must be unique for TFT export.")

    first_decoder_idx = decoder_idx[:, 0]
    origin_idx = first_decoder_idx - 1
    origin_cap = lookup["solar_cap_proxy"].reindex(origin_idx).to_numpy(dtype=float)
    valid_origin = np.isfinite(origin_cap) & (origin_cap > 0)
    if not valid_origin.any():
        raise ValueError("No valid positive origin capacity proxies in TFT test windows.")

    dark_values = lookup["all_hubs_dark"].reindex(decoder_idx.reshape(-1))
    if dark_values.isna().any():
        raise ValueError("Some TFT decoder timestamps have no all_hubs_dark flag.")
    dark_matrix = dark_values.to_numpy(dtype=int).reshape(decoder_idx.shape)

    timestamp_lookup = lookup["timestamp"]
    origin_times = pd.DatetimeIndex(timestamp_lookup.reindex(origin_idx).to_numpy())
    if origin_times.isna().any():
        raise ValueError("Some TFT forecast origins cannot be mapped to timestamps.")

    frames: list[pd.DataFrame] = []
    for horizon in (1, 6, 24):
        j = horizon - 1
        keep = valid_origin
        target_idx = decoder_idx[keep, j]
        target_times = pd.DatetimeIndex(timestamp_lookup.reindex(target_idx).to_numpy())
        origins = origin_times[keep]
        if target_times.isna().any():
            raise ValueError(f"Some h={horizon} decoder indices cannot be mapped to timestamps.")

        delta = target_times - origins
        if not np.all(delta == pd.Timedelta(hours=horizon)):
            bad = np.flatnonzero(delta != pd.Timedelta(hours=horizon))[:5]
            raise ValueError(
                f"Origin/target gap is not {horizon}h for seed={seed}; examples "
                f"{[(str(origins[k]), str(target_times[k])) for k in bad]}"
            )

        dark = dark_matrix[keep, j] == 1
        cap = origin_cap[keep]
        y = normalize_generation_mw_to_ngi(y_mw[keep, j], cap)
        p10 = normalize_generation_mw_to_ngi(q_mw[keep, j, 0], cap)
        p50 = normalize_generation_mw_to_ngi(q_mw[keep, j, 1], cap)
        p90 = normalize_generation_mw_to_ngi(q_mw[keep, j, 2], cap)

        # Apply exactly the same fleet-dark prediction constraint as the
        # existing TFT evaluator and the LightGBM baseline export.
        p10 = np.where(dark, 0.0, p10)
        p50 = np.where(dark, 0.0, p50)
        p90 = np.where(dark, 0.0, p90)

        frames.append(pd.DataFrame({
            "origin_time": origins,
            "target_time": target_times,
            "horizon_h": horizon,
            "seed": seed,
            "y_true": np.asarray(y, dtype=float),
            "p10_tft": np.asarray(p10, dtype=float),
            "p50_tft": np.asarray(p50, dtype=float),
            "p90_tft": np.asarray(p90, dtype=float),
        }))

    result = pd.concat(frames, ignore_index=True)
    key = ["origin_time", "target_time", "horizon_h", "seed"]
    if result.duplicated(key).any():
        raise ValueError(f"Duplicate TFT keys found for seed={seed}.")
    if not np.isfinite(result[["y_true", "p10_tft", "p50_tft", "p90_tft"]].to_numpy()).all():
        raise ValueError(f"Non-finite TFT prediction values found for seed={seed}.")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 1, 2025])
    parser.add_argument("--max-epochs", type=int, default=15)
    args = parser.parse_args()

    if not hasattr(core, "run_single_seed") or not hasattr(core, "build_dataloaders"):
        raise RuntimeError(
            "src/train_tft.py does not expose the expected current functions. "
            "Do not run this patch against a different TFT implementation without reconciling it."
        )

    processed_path = PROCESSED_DIR / "model_ready_dataset.parquet"
    if not processed_path.exists():
        raise FileNotFoundError(f"Missing processed model dataset: {processed_path}")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # This dedicated directory is owned by this matched-export workflow. Remove
    # only its previous per-seed checkpoint files so a smoke test or interrupted
    # run cannot be mistaken for the latest completed training run. The original
    # models/tft directory is never touched.
    for old_checkpoint in CHECKPOINT_DIR.glob("tft_seed*.ckpt"):
        old_checkpoint.unlink()

    # run_single_seed() resolves TFT_DIR from its own module globals. Redirect
    # checkpoints to a clean, dedicated folder to preserve provenance and avoid
    # accidentally loading an older experiment's checkpoint.
    core.TFT_DIR = CHECKPOINT_DIR

    print(f"Reading {processed_path}")
    df = core.prepare_df(pd.read_parquet(processed_path))

    train_mask = df["timestamp"] <= pd.Timestamp(TRAIN_END)
    target_mean = float(df.loc[train_mask, "solar_mw"].mean())
    target_std = float(df.loc[train_mask, "solar_mw"].std())
    if not np.isfinite(target_std) or target_std <= 0:
        raise ValueError(f"Invalid train-only solar standard deviation: {target_std}")
    df["solar_scaled"] = (df["solar_mw"] - target_mean) / target_std

    # Build a test loader once for timestamp-aligned exports. run_single_seed()
    # separately builds the same loaders internally for training/evaluation.
    _, _, test_loader = core.build_dataloaders(df)

    prediction_frames: list[pd.DataFrame] = []
    metric_frames: list[pd.DataFrame] = []
    for seed in args.seeds:
        print(f"\n{'=' * 72}\nTraining seed {seed}; epochs <= {args.max_epochs}\n{'=' * 72}")
        metrics, best_model = core.run_single_seed(
            seed, df, max_epochs=args.max_epochs,
            t_mean=target_mean, t_std=target_std,
        )
        metrics = metrics.copy()
        metrics["seed"] = seed
        metric_frames.append(metrics)

        print(f"Exporting timestamp-level forecasts for seed {seed}...")
        pred = _export_seed_predictions(best_model, test_loader, df, seed)

        # Reconcile the timestamp export against the original in-training
        # evaluator so a shape/index/normalization discrepancy fails loudly.
        for horizon in (1, 6, 24):
            exported_h = pred[pred["horizon_h"] == horizon].sort_values("origin_time")
            reference_h = metrics[metrics["Horizon_h"] == horizon]
            if len(reference_h) != 1:
                raise ValueError(f"Expected one in-training metric row for h={horizon}, seed={seed}.")
            reference = reference_h.iloc[0]
            from src.evaluate import compute_metrics
            check = compute_metrics(
                exported_h["y_true"].to_numpy(dtype=float),
                exported_h["p50_tft"].to_numpy(dtype=float),
                norm_factor=1.0,
                index=pd.DatetimeIndex(exported_h["target_time"]),
            )
            if int(check["N"]) != int(reference["N"]):
                raise ValueError(
                    f"Export N mismatch for h={horizon}, seed={seed}: "
                    f"export={check['N']} vs in-training={reference['N']}"
                )
            for metric_name in ("RMSE", "MAE", "nRMSE_%", "R2"):
                if abs(float(check[metric_name]) - float(reference[metric_name])) > 0.02:
                    raise ValueError(
                        f"Export {metric_name} mismatch for h={horizon}, seed={seed}: "
                        f"export={check[metric_name]} vs in-training={reference[metric_name]}"
                    )

        prediction_frames.append(pred)
        print(
            pred.groupby("horizon_h").size().rename("exported_rows").to_string()
        )
        del best_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    predictions = pd.concat(prediction_frames, ignore_index=True)
    predictions.sort_values(["seed", "horizon_h", "origin_time"], inplace=True)
    predictions.to_csv(PREDICTION_OUT, index=False)

    metrics_df = pd.concat(metric_frames, ignore_index=True)
    metrics_df.to_csv(METRICS_OUT, index=False)

    metadata = {
        "seeds": args.seeds,
        "max_epochs": args.max_epochs,
        "encoder_length": int(core.ENCODER_LEN),
        "prediction_length": int(core.PRED_LEN),
        "quantiles": list(core.QUANTILES),
        "target_pre_scaling": "train-only solar_mw mean and standard deviation",
        "target_evaluation": "origin-aligned NGI",
        "checkpoint_dir": str(CHECKPOINT_DIR),
        "prediction_file": str(PREDICTION_OUT),
        "note": "Predictions from newly trained checkpoints; do not mix with old TFT result CSVs.",
    }
    (RESULTS_DIR / "tft_matched_run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print("\nTFT matched run completed.")
    print(f"Checkpoints: {CHECKPOINT_DIR}")
    print(f"Predictions: {PREDICTION_OUT} ({len(predictions):,} rows)")
    print(f"Metrics: {METRICS_OUT}")


if __name__ == "__main__":
    main()
