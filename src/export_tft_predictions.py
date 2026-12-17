"""Export timestamp-level TFT test predictions from existing Lightning checkpoints.

Requires the same compatible PyTorch Forecasting environment used by src/train_tft.py.
No training is performed. It stops with a clear message if checkpoints are absent.
"""
from __future__ import annotations

import re
import numpy as np
import pandas as pd
import torch
from pytorch_forecasting import TemporalFusionTransformer

from src.config import PROCESSED_DIR, MODELS_DIR, RESULTS_DIR, TRAIN_END
from src.train_tft import (
    prepare_df, build_dataloaders, ENCODER_LEN, PRED_LEN, QUANTILES, TFT_DIR,
)
from src.targets import normalize_generation_mw_to_ngi


def get_checkpoints():
    files = sorted(TFT_DIR.glob("tft_seed*.ckpt"))
    if not files:
        raise FileNotFoundError(
            f"No TFT checkpoints found in {TFT_DIR}. The repository inspection found "
            "no .ckpt/.pt/.pth files. A timestamp-matched comparison cannot be made "
            "from tft_results_solar_ngi_multi_seed.csv alone."
        )
    by_seed = {}
    for path in files:
        match = re.search(r"tft_seed(\d+)", path.name)
        if not match:
            continue
        seed = int(match.group(1))
        current = by_seed.get(seed)
        if current is None or path.stat().st_mtime > current.stat().st_mtime:
            by_seed[seed] = path
    return by_seed


def main() -> None:
    checkpoints = get_checkpoints()
    model_df = pd.read_parquet(PROCESSED_DIR / "model_ready_dataset.parquet")
    df = prepare_df(model_df)

    train_mask = df["timestamp"] <= pd.Timestamp(TRAIN_END)
    target_mean = float(df.loc[train_mask, "solar_mw"].mean())
    target_std = float(df.loc[train_mask, "solar_mw"].std())
    if not np.isfinite(target_std) or target_std <= 0:
        raise ValueError(f"Invalid train-only solar target standard deviation: {target_std}")
    df["solar_scaled"] = (df["solar_mw"] - target_mean) / target_std
    _, _, test_loader = build_dataloaders(df)

    lookup = df.set_index("time_idx").copy()
    if not lookup.index.is_unique:
        raise ValueError("TFT time_idx is not unique")

    outputs = []
    for seed, checkpoint in sorted(checkpoints.items()):
        print(f"Loading TFT seed {seed}: {checkpoint.name}")
        model = TemporalFusionTransformer.load_from_checkpoint(str(checkpoint))
        quantile_result = model.predict(test_loader, mode="quantiles", return_y=True)
        raw_result = model.predict(test_loader, mode="raw", return_x=True)

        q_scaled = quantile_result.output.detach().cpu().numpy()
        y_scaled = quantile_result.y[0].detach().cpu().numpy()
        decoder_idx = raw_result.x["decoder_time_idx"].detach().cpu().numpy().astype(np.int64)

        if decoder_idx.ndim != 2 or decoder_idx.shape[1] != PRED_LEN:
            raise ValueError(f"Unexpected decoder index shape: {decoder_idx.shape}")
        if q_scaled.shape[:2] != decoder_idx.shape or y_scaled.shape != decoder_idx.shape:
            raise ValueError(
                f"TFT output alignment mismatch: q={q_scaled.shape}, y={y_scaled.shape}, idx={decoder_idx.shape}"
            )
        if q_scaled.shape[2] != len(QUANTILES):
            raise ValueError(f"Expected {len(QUANTILES)} quantiles, got {q_scaled.shape[2]}")

        q_mw = q_scaled * target_std + target_mean
        y_mw = y_scaled * target_std + target_mean
        encoder_end_idx = decoder_idx[:, 0] - 1
        cap_origin = lookup["solar_cap_proxy"].reindex(encoder_end_idx).to_numpy(dtype=float)
        valid_cap = np.isfinite(cap_origin) & (cap_origin > 0)
        dark_values = lookup["all_hubs_dark"].reindex(decoder_idx.reshape(-1))
        if dark_values.isna().any():
            raise ValueError("Missing all_hubs_dark values for TFT decoder timestamps")
        dark_matrix = dark_values.to_numpy(dtype=int).reshape(decoder_idx.shape)
        timestamp_lookup = lookup["timestamp"]
        origin_times = pd.DatetimeIndex(timestamp_lookup.reindex(encoder_end_idx).to_numpy())

        for horizon in (1, 6, 24):
            j = horizon - 1
            row_mask = valid_cap
            target_indices = decoder_idx[row_mask, j]
            target_times = pd.DatetimeIndex(timestamp_lookup.reindex(target_indices).to_numpy())
            dark = dark_matrix[row_mask, j] == 1
            y = normalize_generation_mw_to_ngi(y_mw[row_mask, j], cap_origin[row_mask])
            p10 = normalize_generation_mw_to_ngi(q_mw[row_mask, j, 0], cap_origin[row_mask])
            p50 = normalize_generation_mw_to_ngi(q_mw[row_mask, j, 1], cap_origin[row_mask])
            p90 = normalize_generation_mw_to_ngi(q_mw[row_mask, j, 2], cap_origin[row_mask])
            p10 = np.where(dark, 0.0, p10)
            p50 = np.where(dark, 0.0, p50)
            p90 = np.where(dark, 0.0, p90)

            origin = origin_times[row_mask]
            expected_delta = pd.to_datetime(target_times) - pd.to_datetime(origin)
            if not np.all(expected_delta == pd.Timedelta(hours=horizon)):
                raise ValueError(f"TFT origin/target mismatch for horizon {horizon}h")

            outputs.append(pd.DataFrame({
                "origin_time": origin,
                "target_time": target_times,
                "horizon_h": horizon,
                "seed": seed,
                "y_true": np.asarray(y, dtype=float),
                "p10_tft": np.asarray(p10, dtype=float),
                "p50_tft": np.asarray(p50, dtype=float),
                "p90_tft": np.asarray(p90, dtype=float),
            }))
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    result = pd.concat(outputs, ignore_index=True)
    if result.duplicated(["origin_time", "target_time", "horizon_h", "seed"]).any():
        raise ValueError("Duplicate TFT forecast keys detected")
    out = RESULTS_DIR / "tft_test_predictions.csv"
    result.to_csv(out, index=False)
    print(f"Saved {len(result):,} TFT prediction rows to {out}")


if __name__ == "__main__":
    main()
