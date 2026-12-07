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

from src.config import PROCESSED_DIR, MODELS_DIR, RESULTS_DIR, TRAIN_END, VAL_END, RANDOM_SEED
from src.evaluate import compute_metrics

TFT_DIR = MODELS_DIR / "tft"
TFT_DIR.mkdir(parents=True, exist_ok=True)

ENCODER_LEN = 72   # Look back 3 days
PRED_LEN = 24      # Predict next 24 hours
QUANTILES = [0.1, 0.5, 0.9] # P10, P50, P90
TARGET = "solar_cuf"  # Note: If you renamed this to 'solar_ngi' in align_datasets, update it here!


def _pinball(y, p, q):
    d = y - p
    return float(np.mean(np.maximum(q * d, (q - 1.0) * d)))


def prepare_df(df):
    df = df.sort_index().copy()
    df["timestamp"] = df.index
    df["time_idx"] = np.arange(len(df), dtype=int)
    df["group_id"] = "india_grid"
    # TFT requires categorical variables to be strings
    for c in ["indian_season", "is_sunday", "is_indian_holiday", "is_daylight"]:
        df[c] = df[c].astype(int).astype(str)
    return df.reset_index(drop=True)


def run_single_seed(seed, df, max_epochs=15):
    pl.seed_everything(seed)
    print(f"\n--- Training TFT with Seed {seed} ---")
    
    train_end = pd.Timestamp(TRAIN_END)
    val_end = pd.Timestamp(VAL_END)
    tr_cut = int(df.loc[df.timestamp <= train_end, "time_idx"].max())
    va_cut = int(df.loc[df.timestamp <= val_end,   "time_idx"].max())

    known_real = [
        "time_idx","ALLSKY_SFC_SW_DWN","CLRSKY_SFC_SW_DWN","ALLSKY_KT","SZA",
        "T2M","RH2M","WS10M","PRECTOTCORR",
        "ghi_bhadla_rj","ghi_khavda_gj","ghi_pavagada_ka",
        "ghi_rewa_mp","ghi_kurnool_ap",
        "cloud_attenuation_ratio","pv_cell_temp_c",
        "hour_sin","hour_cos","doy_sin","doy_cos",
    ]
    known_cat = ["indian_season", "is_sunday", "is_indian_holiday", "is_daylight"]
    unk_real  = [TARGET, "solar_ramp_1h", "solar_ramp_3h", "kt_volatility_6h"]

    train_ds = TimeSeriesDataSet(
        df[df.time_idx <= tr_cut],
        time_idx="time_idx", target=TARGET, group_ids=["group_id"],
        min_encoder_length=ENCODER_LEN, max_encoder_length=ENCODER_LEN,
        min_prediction_length=PRED_LEN, max_prediction_length=PRED_LEN,
        time_varying_known_categoricals=known_cat,
        time_varying_known_reals=known_real,
        time_varying_unknown_reals=unk_real,
        target_normalizer=GroupNormalizer(groups=["group_id"], transformation=None),
        add_relative_time_idx=True, add_target_scales=True, add_encoder_length=True,
    )
    
    val_ds = TimeSeriesDataSet.from_dataset(
        train_ds, df[(df.time_idx > tr_cut - ENCODER_LEN) & (df.time_idx <= va_cut)],
        predict=False, stop_randomization=True,
    )
    test_ds = TimeSeriesDataSet.from_dataset(
        train_ds, df[df.time_idx > va_cut - ENCODER_LEN],
        predict=False, stop_randomization=True,
    )

    tl = train_ds.to_dataloader(train=True,  batch_size=128, num_workers=0)
    vl = val_ds.to_dataloader(  train=False, batch_size=256, num_workers=0)
    sl = test_ds.to_dataloader( train=False, batch_size=256, num_workers=0)

    # ISSUE 7 FIXED: hidden_size=64, hidden_continuous_size=32 (Matches manuscript)
    tft = TemporalFusionTransformer.from_dataset(
        train_ds, learning_rate=1e-3, hidden_size=64, 
        attention_head_size=4, dropout=0.15, hidden_continuous_size=32, 
        loss=QuantileLoss(quantiles=QUANTILES), log_interval=50,
        reduce_on_plateau_patience=4,
    )

    ckpt = ModelCheckpoint(
        dirpath=str(TFT_DIR), filename=f"tft_{TARGET}_seed{seed}",
        monitor="val_loss", mode="min", save_top_k=1,
    )
    trainer = pl.Trainer(
        max_epochs=max_epochs, accelerator="auto", devices=1,
        gradient_clip_val=0.1,
        callbacks=[EarlyStopping(monitor="val_loss", patience=5, mode="min"), ckpt],
        enable_progress_bar=True, # Keep this on so you can see it running
    )
    
    trainer.fit(tft, train_dataloaders=tl, val_dataloaders=vl)

    print(f"Evaluating Seed {seed} on Test Set...")
    best = TemporalFusionTransformer.load_from_checkpoint(ckpt.best_model_path)
    raw = best.predict(sl, mode="quantiles", return_y=True)
    q = raw.output.cpu().numpy()
    y = raw.y[0].cpu().numpy()

    rows = []
    for h in (1, 6, 24):
        i = h - 1
        yt = y[:, i]
        p10, p50, p90 = q[:, i, 0], q[:, i, 1], q[:, i, 2]
        p10, p50, p90 = (np.clip(x, 0, 1.05) for x in (p10, p50, p90))
        
        m = compute_metrics(yt, p50, norm_factor=1.0)
        picp = float(np.mean((yt >= p10) & (yt <= p90)) * 100)
        mpiw = float(np.mean(p90 - p10))
        pb = float(np.mean([_pinball(yt, p10, .1), _pinball(yt, p50, .5), _pinball(yt, p90, .9)]))
        
        rows.append({
            "Model": "TFT_Quantile", "Target": TARGET, "Horizon_h": h, "Seed": seed,
            **m, "Pinball_Loss": round(pb, 4),
            "PICP_80_%": round(picp, 2), "MPIW": round(mpiw, 4),
        })
        
    # Return results and the best model (so we can plot VSN for the last seed)
    return pd.DataFrame(rows), best


def main():
    print("Loading data...")
    df = prepare_df(pd.read_parquet(PROCESSED_DIR / "model_ready_dataset.parquet"))
    
    # ISSUE 8 FIXED: Run 3 independent seeds
    seeds = [42, 1, 2025] 
    all_results = []
    last_model = None
    
    for seed in seeds:
        res, model = run_single_seed(seed, df, max_epochs=15)
        all_results.append(res)
        last_model = model # Save to generate VSN plots
        
    final_df = pd.concat(all_results, ignore_index=True)
    final_df.to_csv(RESULTS_DIR / f"tft_results_{TARGET}_multi_seed.csv", index=False)
    
    print("\n=== Final TFT Results (Averaged over 3 seeds) ===")
    summary = final_df.groupby("Horizon_h")[["RMSE", "nRMSE_%", "RRE", "PICP_80_%", "Pinball_Loss"]].agg(['mean', 'std']).round(4)
    print(summary.to_string())

    # Generate VSN plots using the last trained model
    print("\nGenerating Variable Selection Network (VSN) plots from final seed...")
    # We need to recreate the test loader to predict
    train_end = pd.Timestamp(TRAIN_END)
    val_end = pd.Timestamp(VAL_END)
    tr_cut = int(df.loc[df.timestamp <= train_end, "time_idx"].max())
    va_cut = int(df.loc[df.timestamp <= val_end,   "time_idx"].max())
    
    # Rebuild test_ds
    train_ds = TimeSeriesDataSet.from_dataset(
        TimeSeriesDataSet(
            df[df.time_idx <= tr_cut], time_idx="time_idx", target=TARGET, group_ids=["group_id"],
            min_encoder_length=ENCODER_LEN, max_encoder_length=ENCODER_LEN,
            min_prediction_length=PRED_LEN, max_prediction_length=PRED_LEN,
            time_varying_known_categoricals=["indian_season", "is_sunday", "is_indian_holiday", "is_daylight"],
            time_varying_known_reals=[
                "time_idx","ALLSKY_SFC_SW_DWN","CLRSKY_SFC_SW_DWN","ALLSKY_KT","SZA",
                "T2M","RH2M","WS10M","PRECTOTCORR","ghi_bhadla_rj","ghi_khavda_gj","ghi_pavagada_ka",
                "ghi_rewa_mp","ghi_kurnool_ap","cloud_attenuation_ratio","pv_cell_temp_c",
                "hour_sin","hour_cos","doy_sin","doy_cos",
            ],
            time_varying_unknown_reals=[TARGET, "solar_ramp_1h", "solar_ramp_3h", "kt_volatility_6h"],
            target_normalizer=GroupNormalizer(groups=["group_id"], transformation=None),
            add_relative_time_idx=True, add_target_scales=True, add_encoder_length=True,
        ), 
        df[df.time_idx > va_cut - ENCODER_LEN], predict=False, stop_randomization=True
    )
    sl = train_ds.to_dataloader(train=False, batch_size=256, num_workers=0)
    
    raw_out = last_model.predict(sl, mode="raw", return_x=True)
    interp = last_model.interpret_output(raw_out.output, reduction="sum")
    for name, fig in last_model.plot_interpretation(interp).items():
        fig.savefig(RESULTS_DIR / f"tft_vsn_{TARGET}_{name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
    print(f"✅ Done! Saved TFT results and VSN plots to {RESULTS_DIR}")


if __name__ == "__main__":
    main()