"""
TFT trained on raw solar_mw. Evaluated on origin-aligned NGI.
- Group encoder pre-fitted on ALL segments (no unseen-group collapse).
- solar_cap_proxy NOT in known features (leak prevention).
- all_hubs_dark physical zero constraint applied at inference.
- Decoder boundary preflight actually enforced.
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.data.encoders import NaNLabelEncoder
from pytorch_forecasting.metrics import QuantileLoss
import matplotlib.pyplot as plt

from src.config import PROCESSED_DIR, MODELS_DIR, RESULTS_DIR, TRAIN_END, VAL_END
from src.evaluate import compute_metrics, compute_quantile_metrics
from src.preflight import (
    assert_splits_nonempty, assert_no_future_proxy_leak,
    assert_decoder_boundary,
)

TFT_DIR = MODELS_DIR / "tft"
TFT_DIR.mkdir(parents=True, exist_ok=True)

ENCODER_LEN = 72
PRED_LEN = 24
QUANTILES = [0.1, 0.5, 0.9]
TARGET = "solar_mw"  # Raw MW (matches evaluation via origin-aligned NGI)
MIN_SEGMENT_LEN = ENCODER_LEN + PRED_LEN + 10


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
    df["static_group"] = "india"
    df = df.drop(columns=["segment_id"])

    df["timestamp"] = df.index
    df["time_idx"] = ((df.index - df.index.min()).total_seconds() // 3600).astype(int)

    for c in ["indian_season", "is_sunday", "is_indian_holiday", "is_daylight"]:
        df[c] = df[c].astype(int).astype(str)

    # Report segment distribution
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

    # Pre-fit on ALL groups in full df so validation/test segments have unique IDs
    group_encoder = NaNLabelEncoder(add_nan=True).fit(df["group_id"].unique())
    static_encoder = NaNLabelEncoder(add_nan=True).fit(["india"])

    # Internal name for group encoder is "__group_id__group_id"
    cat_encoders = {
        "__group_id__group_id": group_encoder,
        "static_group": static_encoder,
    }

    train_df = df[df.time_idx <= tr_cut].copy()
    val_df   = df[df.time_idx <= va_cut].copy()
    test_df  = df.copy()

    train_ds = TimeSeriesDataSet(
        train_df, time_idx="time_idx", target=TARGET, group_ids=["group_id"],
        min_encoder_length=ENCODER_LEN, max_encoder_length=ENCODER_LEN,
        min_prediction_length=PRED_LEN, max_prediction_length=PRED_LEN,
        time_varying_known_categoricals=known_cat,
        time_varying_known_reals=known_real,
        time_varying_unknown_reals=unk_real,
        target_normalizer=GroupNormalizer(groups=["static_group"], transformation=None),
        categorical_encoders=cat_encoders,
        add_relative_time_idx=True, add_target_scales=True, add_encoder_length=True,
        allow_missing_timesteps=False,
    )

    val_ds = TimeSeriesDataSet.from_dataset(
        train_ds, val_df, predict=False, stop_randomization=True,
        min_prediction_idx=tr_cut + 1,
    )
    test_ds = TimeSeriesDataSet.from_dataset(
        train_ds, test_df, predict=False, stop_randomization=True,
        min_prediction_idx=va_cut + 1,
    )

    assert_splits_nonempty(train_df, val_df, test_df)
    assert_decoder_boundary(val_ds, min_dec_idx=tr_cut + 1, name="val_ds")
    assert_decoder_boundary(test_ds, min_dec_idx=va_cut + 1, name="test_ds")

    tl = train_ds.to_dataloader(train=True,  batch_size=128, num_workers=0)
    vl = val_ds.to_dataloader(  train=False, batch_size=256, num_workers=0)
    sl = test_ds.to_dataloader( train=False, batch_size=256, num_workers=0)
    return tl, vl, sl


def run_single_seed(seed, df, max_epochs=15):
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
    q_mw = raw.output.cpu().numpy()  # (N, PRED_LEN, 3) — MW space
    y_mw = raw.y[0].cpu().numpy()    # (N, PRED_LEN)     — MW space

    raw_out = best.predict(sl, mode="raw", return_x=True)
    decoder_time_idx = raw_out.x["decoder_time_idx"].cpu().numpy()

    ts_to_timestamp = dict(zip(df["time_idx"], df["timestamp"]))
    ts_to_capproxy  = dict(zip(df["time_idx"], df["solar_cap_proxy"]))
    ts_to_dark      = dict(zip(df["time_idx"], df["all_hubs_dark"]))

    rows = []
    for h in (1, 6, 24):
        i = h - 1
        encoder_end_idx = decoder_time_idx[:, 0] - 1
        decoder_idx = decoder_time_idx[:, i]

        cap_origin = np.array([ts_to_capproxy.get(idx, np.nan) for idx in encoder_end_idx])
        dark_at_target = np.array([ts_to_dark.get(idx, 0) for idx in decoder_idx])
        valid = np.isfinite(cap_origin) & (cap_origin > 0)

        if valid.sum() == 0:
            print(f"  ⚠ {h}h: 0 valid windows")
            continue

        yt_mw  = y_mw[valid, i].copy()
        p10_mw = q_mw[valid, i, 0].copy()
        p50_mw = q_mw[valid, i, 1].copy()
        p90_mw = q_mw[valid, i, 2].copy()

        # all_hubs_dark physical constraint (same as LightGBM/ablation)
        dark_v = dark_at_target[valid]
        yt_mw  = np.where(dark_v == 1, 0.0, yt_mw)
        p10_mw = np.where(dark_v == 1, 0.0, p10_mw)
        p50_mw = np.where(dark_v == 1, 0.0, p50_mw)
        p90_mw = np.where(dark_v == 1, 0.0, p90_mw)

        # Origin-aligned NGI: divide by capacity proxy at forecast origin
        cap_o = cap_origin[valid]
        yt_ngi  = np.clip(yt_mw  / cap_o, 0, 1.05)
        p10_ngi = np.clip(p10_mw / cap_o, 0, 1.05)
        p50_ngi = np.clip(p50_mw / cap_o, 0, 1.05)
        p90_ngi = np.clip(p90_mw / cap_o, 0, 1.05)

        eval_times = pd.DatetimeIndex([
            ts_to_timestamp[idx] for idx, v in zip(decoder_idx, valid) if v
        ])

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

    seeds = [42, 1, 2025]
    results, last_model = [], None
    for seed in seeds:
        res, model = run_single_seed(seed, df, max_epochs=15)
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