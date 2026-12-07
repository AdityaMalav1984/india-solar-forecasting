import numpy as np
import pandas as pd
import lightgbm as lgb
from src.config import PROCESSED_DIR, RESULTS_DIR, TRAIN_END, VAL_END, RANDOM_SEED
from src.evaluate import compute_metrics

HORIZONS = [1, 6, 24]
TARGET = "solar_ngi" # Renamed from solar_cuf

LAG_PAST = [
    "solar_ngi_lag_1", "solar_ngi_lag_2", "solar_ngi_lag_3",
    "solar_ngi_lag_24", "solar_ngi_lag_168",
    "net_load_lag_1", "net_load_lag_24", "net_load_lag_168",
]
CAL_FUT = [
    "hour_sin", "hour_cos", "doy_sin", "doy_cos",
    "indian_season", "is_sunday", "is_indian_holiday",
]
WX_FUT = [
    "ALLSKY_SFC_SW_DWN", "CLRSKY_SFC_SW_DWN", "ALLSKY_KT", "SZA",
    "T2M", "RH2M", "WS10M", "PRECTOTCORR",
    "ghi_bhadla_rj", "ghi_khavda_gj", "ghi_pavagada_ka",
    "ghi_rewa_mp", "ghi_kurnool_ap",
]
PHYS_PAST = ["solar_ramp_1h", "solar_ramp_3h", "kt_volatility_6h"]
PHYS_FUT  = ["cloud_attenuation_ratio", "pv_cell_temp_c", "is_daylight"]

CONFIGS = {
    "A_Lag_Only":           {"past": LAG_PAST,              "future": CAL_FUT},
    "B_Lag_Weather":        {"past": LAG_PAST,              "future": CAL_FUT + WX_FUT},
    "C_Lag_Weather_Physics":{"past": LAG_PAST + PHYS_PAST,  "future": CAL_FUT + WX_FUT + PHYS_FUT},
}


def run_ablation():
    print("Loading dataset...")
    df = pd.read_parquet(PROCESSED_DIR / "model_ready_dataset.parquet")
    rows = []

    for h in HORIZONS:
        print(f"\n=== Ablation for Horizon {h}h ===")
        base_nrmse = None
        
        for name, cfg in CONFIGS.items():
            # Prepare Data
            Xp = df[cfg["past"]]
            Xf = df[cfg["future"]].shift(-h)
            d = pd.concat([Xp, Xf], axis=1)
            d["y_true"]          = df[TARGET].shift(-h)
            d["y_persist"]       = df[TARGET].shift(24 - h)
            d["target_daylight"] = df["is_daylight"].shift(-h)
            d["target_time"]     = d.index + pd.Timedelta(hours=h)
            d = d.dropna()

            # Split based on TARGET time to prevent leakage
            te, ve = pd.Timestamp(TRAIN_END), pd.Timestamp(VAL_END)
            tr = d[d.target_time <= te]
            va = d[(d.target_time > te) & (d.target_time <= ve)]
            te_ = d[d.target_time > ve]
            fc = cfg["past"] + cfg["future"]

            # Train
            model = lgb.LGBMRegressor(
                objective="regression", n_estimators=2000, learning_rate=0.03,
                num_leaves=63, colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
                random_state=RANDOM_SEED, n_jobs=-1, verbose=-1,
            )
            model.fit(
                tr[fc], tr.y_true,
                eval_set=[(va[fc], va.y_true)], eval_metric="rmse",
                callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
            )
            
            # Predict
            p = model.predict(te_[fc])
            p = np.clip(p, 0, 1.05)
            if "is_daylight" in fc:
                p = np.where(te_.target_daylight.values == 0, 0.0, p)

            # Evaluate
            # FIX: Pass index=te_.index for strict timestamp-aware RRE
            m = compute_metrics(
                te_.y_true.values, p, te_.y_persist.values, norm_factor=1.0,
                index=te_.index  
            )
            
            if base_nrmse is None:
                base_nrmse = m["nRMSE_%"]
                
            rows.append({
                "Horizon_h": h, "Config": name, "Num_Features": len(fc),
                "RMSE": m["RMSE"], "nRMSE_%": m["nRMSE_%"],
                "Delta_nRMSE_%": round(m["nRMSE_%"] - base_nrmse, 2),
                "RRE": m["RRE"], "Skill_Score": m["Skill_Score"],
            })
            
            print(f"  {name:22s} | nRMSE: {m['nRMSE_%']:.2f}% | Delta: {rows[-1]['Delta_nRMSE_%']:+.2f}%")

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / f"ablation_table_{TARGET}.csv", index=False)
    print(f"\n✅ Saved ablation table to {RESULTS_DIR / f'ablation_table_{TARGET}.csv'}")


if __name__ == "__main__":
    run_ablation()