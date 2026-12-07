import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import QuantileLoss
import matplotlib.pyplot as plt

from src.config import PROCESSED_DIR, MODELS_DIR, RESULTS_DIR, TRAIN_END, VAL_END
from src.evaluate import compute_metrics

TFT_DIR = MODELS_DIR / "tft"
TFT_DIR.mkdir(parents=True, exist_ok=True)

ENCODER_LEN = 72; PRED_LEN = 24
QUANTILES = [0.1, 0.5, 0.9]
TARGET = "solar_ngi"

def _pinball(y, p, q):
    d = y - p
    return float(np.mean(np.maximum(q * d, (q - 1.0) * d)))

def prepare_df(df):
    df = df.sort_index().copy()
    df = df.dropna().copy()
    
    # Single group ID + allow_missing_timesteps=True handles gaps
    df["group_id"] = "india_grid"
    
    df["timestamp"] = df.index
    df["time_idx"] = ((df.index - df.index.min()).total_seconds() // 3600).astype(int)
    
    for c in ["indian_season", "is_sunday", "is_indian_holiday", "is_daylight"]:
        df[c] = df[c].astype(int).astype(str)
    
    # Preflight
    train_end = pd.Timestamp(TRAIN_END)
    n_train = (df.timestamp <= train_end).sum()
    n_total = len(df)
    print(f"  - Train rows: {n_train}, Total: {n_total}")
    print(f"  - Time gaps present: {(df.time_idx.diff().dropna() > 1).sum()}")
    
    return df.reset_index(drop=True)

def build_dataloaders(df):
    train_end = pd.Timestamp(TRAIN_END); val_end = pd.Timestamp(VAL_END)
    tr_cut = int(df.loc[df.timestamp <= train_end, "time_idx"].max())
    va_cut = int(df.loc[df.timestamp <= val_end, "time_idx"].max())

    known_real = [
        "time_idx","ALLSKY_SFC_SW_DWN","CLRSKY_SFC_SW_DWN","ALLSKY_KT","SZA","T2M","RH2M","WS10M","PRECTOTCORR",
        "ghi_bhadla_rj","ghi_khavda_gj","ghi_pavagada_ka","ghi_rewa_mp","ghi_kurnool_ap",
        "cloud_attenuation_ratio","pv_cell_temp_c","hour_sin","hour_cos","doy_sin","doy_cos",
    ]
    known_cat = ["indian_season", "is_sunday", "is_indian_holiday", "is_daylight"]
    unk_real  = [TARGET, "solar_ramp_1h", "solar_ramp_3h", "kt_volatility_6h"]

    train_df = df[df.time_idx <= tr_cut].copy()

    train_ds = TimeSeriesDataSet(
        train_df, time_idx="time_idx", target=TARGET, group_ids=["group_id"],
        min_encoder_length=ENCODER_LEN, max_encoder_length=ENCODER_LEN,
        min_prediction_length=PRED_LEN, max_prediction_length=PRED_LEN,
        time_varying_known_categoricals=known_cat, time_varying_known_reals=known_real,
        time_varying_unknown_reals=unk_real,
        target_normalizer=GroupNormalizer(groups=["group_id"], transformation=None),
        add_relative_time_idx=True, add_target_scales=True, add_encoder_length=True,
        allow_missing_timesteps=True,  # Handles time_idx gaps
    )
    
    # FIX: Build val/test from FULL df with min_prediction_idx
    # This preserves 72h encoder history across the split boundary
    val_ds = TimeSeriesDataSet.from_dataset(
        train_ds, df, predict=False, stop_randomization=True,
        min_prediction_idx=tr_cut + 1
    )
    test_ds = TimeSeriesDataSet.from_dataset(
        train_ds, df, predict=False, stop_randomization=True,
        min_prediction_idx=va_cut + 1
    )

    tl = train_ds.to_dataloader(train=True,  batch_size=128, num_workers=0)
    vl = val_ds.to_dataloader(  train=False, batch_size=256, num_workers=0)
    sl = test_ds.to_dataloader( train=False, batch_size=256, num_workers=0)
    return tl, vl, sl

def run_single_seed(seed, df, max_epochs=15):
    pl.seed_everything(seed)
    print(f"\n--- Training TFT with Seed {seed} ---")
    tl, vl, sl = build_dataloaders(df)

    tft = TemporalFusionTransformer.from_dataset(
        tl.dataset, learning_rate=1e-3, hidden_size=64, attention_head_size=4, 
        dropout=0.15, hidden_continuous_size=32, loss=QuantileLoss(quantiles=QUANTILES), 
        log_interval=50, reduce_on_plateau_patience=4,
    )

    ckpt = ModelCheckpoint(dirpath=str(TFT_DIR), filename=f"tft_{TARGET}_seed{seed}", monitor="val_loss", mode="min", save_top_k=1)
    trainer = pl.Trainer(
        max_epochs=max_epochs, accelerator="auto", devices=1, gradient_clip_val=0.1,
        callbacks=[EarlyStopping(monitor="val_loss", patience=5, mode="min"), ckpt], enable_progress_bar=True
    )
    trainer.fit(tft, train_dataloaders=tl, val_dataloaders=vl)

    print(f"Evaluating Seed {seed} on Test Set...")
    best = TemporalFusionTransformer.load_from_checkpoint(ckpt.best_model_path)
    
    raw = best.predict(sl, mode="quantiles", return_y=True)
    q = raw.output.cpu().numpy()
    y = raw.y[0].cpu().numpy()
    
    raw_out = best.predict(sl, mode="raw", return_x=True)
    decoder_time_idx = raw_out.x["decoder_time_idx"].cpu().numpy()
    ts_map = dict(zip(df["time_idx"], df["timestamp"]))

    rows = []
    for h in (1, 6, 24):
        i = h - 1
        yt = y[:, i]
        p10, p50, p90 = q[:, i, 0], q[:, i, 1], q[:, i, 2]
        p10, p50, p90 = (np.clip(x, 0, 1.05) for x in (p10, p50, p90))
        
        # Only evaluate predictions for which decoder timestamp exists in original data
        # (excludes any synthetic rows if any snuck in via allow_missing_timesteps)
        valid_mask = np.array([idx in ts_map for idx in decoder_time_idx[:, i]])
        if not valid_mask.all():
            print(f"  - Warning: {h}h horizon has {(~valid_mask).sum()} invalid decoder timestamps")
        
        eval_times = pd.DatetimeIndex([ts_map[idx] for idx, valid in zip(decoder_time_idx[:, i], valid_mask) if valid])
        yt_v = yt[valid_mask]
        p50_v = p50[valid_mask]
        
        m = compute_metrics(yt_v, p50_v, norm_factor=1.0, index=eval_times)
        
        picp = float(np.mean((yt_v >= p10[valid_mask]) & (yt_v <= p90[valid_mask])) * 100)
        mpiw = float(np.mean(p90[valid_mask] - p10[valid_mask]))
        pb = float(np.mean([
            _pinball(yt_v, p10[valid_mask], .1), 
            _pinball(yt_v, p50_v, .5), 
            _pinball(yt_v, p90[valid_mask], .9)
        ]))
        
        rows.append({
            "Model": "TFT_Quantile", "Target": TARGET, "Horizon_h": h, "Seed": seed,
            **m, "Pinball_Loss": round(pb, 4), "PICP_80_%": round(picp, 2), "MPIW": round(mpiw, 4),
        })
    return pd.DataFrame(rows), best

def main():
    print("Preparing data...")
    df = prepare_df(pd.read_parquet(PROCESSED_DIR / "model_ready_dataset.parquet"))
    
    seeds = [42, 1, 2025] 
    all_results = []
    last_model = None
    
    for seed in seeds:
        res, model = run_single_seed(seed, df, max_epochs=15)
        all_results.append(res)
        last_model = model
        
    final_df = pd.concat(all_results, ignore_index=True)
    final_df.to_csv(RESULTS_DIR / f"tft_results_{TARGET}_multi_seed.csv", index=False)
    
    print("\n=== Final TFT Results (Averaged over 3 seeds) ===")
    summary = final_df.groupby("Horizon_h")[["RMSE", "nRMSE_%", "RRE", "PICP_80_%", "Pinball_Loss"]].agg(['mean', 'std']).round(4)
    print(summary.to_string())

    print("\nGenerating VSN plots...")
    _, _, sl = build_dataloaders(df) 
    raw_out = last_model.predict(sl, mode="raw", return_x=True)
    interp = last_model.interpret_output(raw_out.output, reduction="sum")
    for name, fig in last_model.plot_interpretation(interp).items():
        fig.savefig(RESULTS_DIR / f"tft_vsn_{TARGET}_{name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
    print(f"✅ Done!")

if __name__ == "__main__":
    main()