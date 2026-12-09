"""TFT trained on pre-scaled solar_mw; origin-aligned NGI at evaluation."""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer
from pytorch_forecasting.data.encoders import NaNLabelEncoder, TorchNormalizer
from pytorch_forecasting.metrics import QuantileLoss
import matplotlib.pyplot as plt

from src.config import PROCESSED_DIR, MODELS_DIR, RESULTS_DIR, TRAIN_END, VAL_END
from src.evaluate import compute_metrics, compute_quantile_metrics
from src.preflight import (
    assert_splits_nonempty, assert_no_future_proxy_leak,
    assert_decoder_boundary,
)
from src.targets import normalize_generation_mw_to_ngi

TFT_DIR = MODELS_DIR / "tft"
TFT_DIR.mkdir(parents=True, exist_ok=True)

ENCODER_LEN = 72
PRED_LEN = 24
QUANTILES = [0.1, 0.5, 0.9]
TARGET = "solar_scaled"   # pre-scaled target; inverted to MW at evaluation
MIN_SEGMENT_LEN = ENCODER_LEN + PRED_LEN + 10


def _pinball(y, p, q):
    d = y - p
    return float(np.mean(np.maximum(q * d, (q - 1.0) * d)))


def prepare_df(df):
    df = df.sort_index().copy()
    df = df.dropna().copy()

    is_gap = (df.index.to_series().diff() != pd.Timedelta(hours=1)).astype(int)
    df["segment_id"] = is_gap.cumsum()

    seg_lens = df.groupby("segment_id").size()
    valid = seg_lens[seg_lens >= MIN_SEGMENT_LEN].index
    df = df[df.segment_id.isin(valid)].copy()
    print(f"  - Kept {len(valid)} segments (>= {MIN_SEGMENT_LEN}h)")

    df["group_id"] = "seg_" + df["segment_id"].astype(str)
    df = df.drop(columns=["segment_id"])

    df["timestamp"] = df.index
    df["time_idx"] = ((df.index - df.index.min()).total_seconds() // 3600).astype(int)

    for c in ["indian_season", "is_sunday", "is_indian_holiday", "is_daylight"]:
        df[c] = df[c].astype(int).astype(str)

    tr_end = pd.Timestamp(TRAIN_END); va_end = pd.Timestamp(VAL_END)
    train_segs = set(df.loc[df.timestamp <= tr_end, "group_id"])
    val_segs   = set(df.loc[(df.timestamp > tr_end) & (df.timestamp <= va_end), "group_id"])
    test_segs  = set(df.loc[df.timestamp > va_end, "group_id"])
    print(f"  - Segments: train={len(train_segs)}, "
          f"val-only={len(val_segs - train_segs)}, "
          f"test-only={len(test_segs - train_segs - val_segs)}")

    return df.reset_index(drop=True)


def build_dataloaders(df):
    train_end = pd.Timestamp(TRAIN_END)
    val_end   = pd.Timestamp(VAL_END)
    tr_cut = int(df.loc[df.timestamp <= train_end, "time_idx"].max())
    va_cut = int(df.loc[df.timestamp <= val_end, "time_idx"].max())
    max_idx = int(df["time_idx"].max())

    known_real = [
        "time_idx", "ALLSKY_SFC_SW_DWN", "CLRSKY_SFC_SW_DWN", "ALLSKY_KT",
        "SZA", "T2M", "RH2M", "WS10M", "PRECTOTCORR",
        "ghi_bhadla_rj", "ghi_khavda_gj", "ghi_pavagada_ka",
        "ghi_rewa_mp", "ghi_kurnool_ap",
        "cloud_attenuation_ratio", "pv_temperature_proxy_c",
        "daylight_fraction",
        "hour_sin", "hour_cos", "doy_sin", "doy_cos",
    ]
    assert_no_future_proxy_leak(known_real)

    known_cat = ["indian_season", "is_sunday", "is_indian_holiday", "is_daylight"]
    unk_real  = [TARGET, "solar_ngi", "solar_ramp_1h", "solar_ramp_3h", "kt_volatility_6h"]

    group_encoder = NaNLabelEncoder(add_nan=True).fit(df["group_id"].unique())
    cat_encoders = {"__group_id__group_id": group_encoder}

    # Target is already pre-scaled → identity normalizer
    target_norm = TorchNormalizer(method="identity")

    assert_splits_nonempty(
        df[df.timestamp <= train_end],
        df[(df.timestamp > train_end) & (df.timestamp <= val_end)],
        df[df.timestamp > val_end],
    )

    # Template dataset fitted on full df so categorical encoders see all segments.
    # (max_prediction_idx is not accepted by __init__ in PF 1.0.0.)
    template_ds = TimeSeriesDataSet(
        df,
        time_idx="time_idx", target=TARGET, group_ids=["group_id"],
        min_encoder_length=ENCODER_LEN, max_encoder_length=ENCODER_LEN,
        min_prediction_length=PRED_LEN, max_prediction_length=PRED_LEN,
        min_prediction_idx=0,
        time_varying_known_categoricals=known_cat,
        time_varying_known_reals=known_real,
        time_varying_unknown_reals=unk_real,
        target_normalizer=target_norm,
        categorical_encoders=cat_encoders,
        add_relative_time_idx=True, add_target_scales=True, add_encoder_length=True,
        allow_missing_timesteps=False,
    )

    # Split via DataFrame truncation + min_prediction_idx.
    train_df = df[df.time_idx <= tr_cut].copy()
    val_df   = df[df.time_idx <= va_cut].copy()

    train_ds = TimeSeriesDataSet.from_dataset(
        template_ds, train_df, predict=False, stop_randomization=True,
        min_prediction_idx=0,
    )
    val_ds = TimeSeriesDataSet.from_dataset(
        template_ds, val_df, predict=False, stop_randomization=True,
        min_prediction_idx=tr_cut + 1,
    )
    test_ds = TimeSeriesDataSet.from_dataset(
        template_ds, df, predict=False, stop_randomization=True,
        min_prediction_idx=va_cut + 1,
    )

    assert_decoder_boundary(train_ds, max_dec_idx=tr_cut,
                            expected_decoder_len=PRED_LEN, name="train_ds")
    assert_decoder_boundary(val_ds, min_dec_idx=tr_cut + 1, max_dec_idx=va_cut,
                            expected_decoder_len=PRED_LEN, name="val_ds")
    assert_decoder_boundary(test_ds, min_dec_idx=va_cut + 1, max_dec_idx=max_idx,
                            expected_decoder_len=PRED_LEN, name="test_ds")

    tl = train_ds.to_dataloader(train=True,  batch_size=128, num_workers=0)
    vl = val_ds.to_dataloader(  train=False, batch_size=256, num_workers=0)
    sl = test_ds.to_dataloader( train=False, batch_size=256, num_workers=0)
    return tl, vl, sl


def run_single_seed(seed, df, max_epochs=15, t_mean=0.0, t_std=1.0):
    pl.seed_everything(seed)
    print(f"\n--- Seed {seed} ---")
    tl, vl, sl = build_dataloaders(df)

    tft = TemporalFusionTransformer.from_dataset(
        tl.dataset, learning_rate=1e-3, hidden_size=64, attention_head_size=4,
        dropout=0.15, hidden_continuous_size=32,
        loss=QuantileLoss(quantiles=QUANTILES),
        log_interval=50, reduce_on_plateau_patience=4,
    )

    ckpt = ModelCheckpoint(
        dirpath=str(TFT_DIR), filename=f"tft_seed{seed}",
        monitor="val_loss", mode="min", save_top_k=1,
    )
    trainer = pl.Trainer(
        max_epochs=max_epochs, accelerator="auto", devices=1,
        gradient_clip_val=0.1,
        callbacks=[EarlyStopping(monitor="val_loss", patience=5, mode="min"), ckpt],
        enable_progress_bar=True,
    )
    trainer.fit(tft, train_dataloaders=tl, val_dataloaders=vl)

    print(f"Evaluating seed {seed}...")
    best = TemporalFusionTransformer.load_from_checkpoint(ckpt.best_model_path)
    raw = best.predict(sl, mode="quantiles", return_y=True)
    q_scaled = raw.output.cpu().numpy()
    y_scaled = raw.y[0].cpu().numpy()

    # ----- INVERT PRE-SCALING to recover MW -----
    q_mw = q_scaled * t_std + t_mean
    y_mw = y_scaled * t_std + t_mean

    raw_out = best.predict(sl, mode="raw", return_x=True)
    decoder_time_idx = raw_out.x["decoder_time_idx"].cpu().numpy()
    decoder_idx = decoder_time_idx.astype(np.int64)

    if decoder_idx.ndim != 2:
        raise ValueError(f"Unexpected decoder_time_idx shape: {decoder_idx.shape}")
    if decoder_idx.shape[1] != PRED_LEN:
        raise ValueError(
            f"Expected decoder length {PRED_LEN}, got {decoder_idx.shape[1]}"
        )
    if q_mw.shape[0] != y_mw.shape[0] or q_mw.shape[0] != decoder_idx.shape[0]:
        raise ValueError(
            f"Batch mismatch: q_mw={q_mw.shape}, y_mw={y_mw.shape}, "
            f"decoder_idx={decoder_idx.shape}"
        )
    if q_mw.shape[1] != PRED_LEN or y_mw.shape[1] != PRED_LEN:
        raise ValueError(
            f"Wrong PRED_LEN: q_mw={q_mw.shape}, y_mw={y_mw.shape}, "
            f"expected {PRED_LEN}"
        )
    if q_mw.shape[2] != len(QUANTILES):
        raise ValueError(
            f"q_mw has {q_mw.shape[2]} quantiles, expected {len(QUANTILES)}"
        )

    lookup = df.set_index("time_idx").copy()
    if not lookup.index.is_unique:
        raise ValueError("time_idx must be unique for TFT evaluation")

    encoder_end_idx = decoder_idx[:, 0] - 1
    cap_origin = lookup["solar_cap_proxy"].reindex(encoder_end_idx).to_numpy(dtype=float)

    valid_cap = np.isfinite(cap_origin) & (cap_origin > 0)
    if not valid_cap.any():
        raise ValueError("No valid positive origin capacity proxies for TFT evaluation")

    dark_lookup = lookup["all_hubs_dark"].reindex(decoder_idx.reshape(-1))
    if dark_lookup.isna().any():
        raise ValueError("Some decoder timestamps have no all_hubs_dark mapping")
    dark_matrix = dark_lookup.to_numpy(dtype=int).reshape(decoder_idx.shape)

    timestamp_lookup = lookup["timestamp"]

    rows = []
    for h in (1, 6, 24):
        i = h - 1
        valid = valid_cap.copy()
        if valid.sum() == 0:
            raise ValueError(f"No valid TFT windows for horizon {h}")

        yt_mw = y_mw[valid, i].copy()
        p10_mw = q_mw[valid, i, 0].copy()
        p50_mw = q_mw[valid, i, 1].copy()
        p90_mw = q_mw[valid, i, 2].copy()

        dark_v = dark_matrix[valid, i]
        p10_mw = np.where(dark_v == 1, 0.0, p10_mw)
        p50_mw = np.where(dark_v == 1, 0.0, p50_mw)
        p90_mw = np.where(dark_v == 1, 0.0, p90_mw)

        cap_o = cap_origin[valid]

        yt_ngi  = normalize_generation_mw_to_ngi(yt_mw, cap_o)
        p10_ngi = normalize_generation_mw_to_ngi(p10_mw, cap_o)
        p50_ngi = normalize_generation_mw_to_ngi(p50_mw, cap_o)
        p90_ngi = normalize_generation_mw_to_ngi(p90_mw, cap_o)

        eval_indices = decoder_idx[valid, i]
        eval_times = pd.DatetimeIndex(timestamp_lookup.reindex(eval_indices).to_numpy())

        m = compute_metrics(yt_ngi, p50_ngi, norm_factor=1.0, index=eval_times)
        qm = compute_quantile_metrics(yt_ngi, p10_ngi, p50_ngi, p90_ngi)

        rows.append({
            "Model": "TFT_Quantile", "Target": "solar_ngi",
            "Horizon_h": h, "Seed": seed, **m, **qm,
        })
    return pd.DataFrame(rows), best


def main():
    print("Preparing data...")
    df = prepare_df(pd.read_parquet(PROCESSED_DIR / "model_ready_dataset.parquet"))

    # ---------------------------------------------------------------
    # Pre-scale solar_mw using TRAIN-ONLY statistics.
    #
    # Rationale: EncoderNormalizer's per-window normalization is
    # degenerate for solar (nighttime windows have std≈0), which
    # collapses the predictive distribution and produces PICP@80 of
    # ~28%. A single global pre-scale (train-only stats) followed by
    # an identity normalizer in TFT gives a well-conditioned target.
    # Inversion at evaluation recovers MW, which is then normalized
    # by the origin cap_proxy into the origin-aligned NGI scale.
    # ---------------------------------------------------------------
    train_mask = df["timestamp"] <= pd.Timestamp(TRAIN_END)
    t_mean = float(df.loc[train_mask, "solar_mw"].mean())
    t_std  = float(df.loc[train_mask, "solar_mw"].std())
    if not np.isfinite(t_std) or t_std <= 0:
        raise ValueError(f"Invalid train std for solar_mw: {t_std}")
    print(f"  - Target pre-scaling: train mean={t_mean:.2f}, std={t_std:.2f}")
    df["solar_scaled"] = (df["solar_mw"] - t_mean) / t_std

    seeds = [42, 1, 2025]
    results, last_model = [], None
    for seed in seeds:
        res, model = run_single_seed(
            seed, df, max_epochs=15, t_mean=t_mean, t_std=t_std
        )
        results.append(res)
        last_model = model

    final = pd.concat(results, ignore_index=True)
    out = RESULTS_DIR / "tft_results_solar_ngi_multi_seed.csv"
    final.to_csv(out, index=False)

    print(f"\n=== Aggregated ({len(seeds)} seeds) ===")
    agg = final.groupby("Horizon_h").agg({
        "RMSE": ["mean", "std"], "nRMSE_%": ["mean", "std"],
        "RRE": ["mean", "std"], "PICP_80_%": ["mean", "std"],
        "Pinball_Loss": ["mean", "std"],
        "Quantile_Crossing_%": ["mean", "std"], "N_Valid": "mean",
    }).round(4)
    print(agg.to_string())

    print("\nGenerating VSN plots...")
    _, _, sl = build_dataloaders(df)
    raw_out = last_model.predict(sl, mode="raw", return_x=True)
    interp = last_model.interpret_output(raw_out.output, reduction="sum")
    for name, fig in last_model.plot_interpretation(interp).items():
        fig.savefig(RESULTS_DIR / f"tft_vsn_solar_ngi_{name}.png",
                    dpi=300, bbox_inches="tight")
        plt.close(fig)
    print(f"✅ Saved to {out}")


if __name__ == "__main__":
    main()