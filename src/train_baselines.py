import numpy as np
import pandas as pd
import lightgbm as lgb
import shap
import matplotlib.pyplot as plt

from src.config import PROCESSED_DIR, MODELS_DIR, RESULTS_DIR, TRAIN_END, VAL_END, RANDOM_SEED
from src.evaluate import evaluate_by_regime

HORIZONS = [1, 6, 24]
TARGETS  = ["solar_ngi", "net_load_mw"] # Renamed from solar_cuf

PAST_FEATURES = [
    "solar_ngi_lag_1", "solar_ngi_lag_2", "solar_ngi_lag_3",
    "solar_ngi_lag_24", "solar_ngi_lag_168",
    "net_load_lag_1", "net_load_lag_2", "net_load_lag_3",
    "net_load_lag_24", "net_load_lag_168",
    "solar_ramp_1h", "solar_ramp_3h", "kt_volatility_6h",
]

# NOTE: NASA POWER provides historical reanalysis weather. 
# Using target-time weather (shift(-h)) constitutes an ORACLE-WEATHER upper-bound experiment,
# representing accuracy if a perfect Numerical Weather Prediction (NWP) existed.
ORACLE_FUTURE_FEATURES = [
    "ALLSKY_SFC_SW_DWN","CLRSKY_SFC_SW_DWN","ALLSKY_KT","SZA",
    "T2M","RH2M","WS10M","PRECTOTCORR",
    "ghi_bhadla_rj","ghi_khavda_gj","ghi_pavagada_ka",
    "ghi_rewa_mp","ghi_kurnool_ap",
    "cloud_attenuation_ratio","pv_cell_temp_c","is_daylight",
    "hour_sin","hour_cos","doy_sin","doy_cos",
    "indian_season","is_sunday","is_indian_holiday",
]


def prepare_horizon_data(df, target, h):
    """Align past features at time t with future exogenous features and target at t + h."""
    X_past = df[PAST_FEATURES]
    X_future = df[ORACLE_FUTURE_FEATURES].shift(-h)
    data = pd.concat([X_past, X_future], axis=1)
    
    data["y_true"]          = df[target].shift(-h)
    data["y_persist"]       = df[target].shift(24 - h)
    data["target_season"]   = df["indian_season"].shift(-h)
    data["target_daylight"] = df["is_daylight"].shift(-h)
    data["target_time"]     = data.index + pd.Timedelta(hours=h)
    return data.dropna()


def split_by_target_time(h_df):
    """Strict chronological split based on TARGET time to prevent leakage."""
    te, ve = pd.Timestamp(TRAIN_END), pd.Timestamp(VAL_END)
    train = h_df[h_df.target_time <= te]
    val   = h_df[(h_df.target_time > te) & (h_df.target_time <= ve)]
    test  = h_df[h_df.target_time > ve]
    return train, val, test


def _shap_plot(model, X, target, h):
    """Generate publication-ready 300-DPI SHAP beeswarm plot."""
    print(f"    Generating SHAP plot for {target} {h}h...")
    smp = X.sample(n=min(1000, len(X)), random_state=RANDOM_SEED)
    sv = shap.TreeExplainer(model).shap_values(smp)
    plt.figure(figsize=(10, 6))
    shap.summary_plot(sv, smp, max_display=15, show=False)
    plt.title(f"SHAP — {target} ({h}h Ahead)")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"shap_{target}_h{h}.png", dpi=300, bbox_inches="tight")
    plt.close()


def run_baselines():
    print("Loading feature-engineered dataset...")
    df = pd.read_parquet(PROCESSED_DIR / "model_ready_dataset.parquet")
    feats = PAST_FEATURES + ORACLE_FUTURE_FEATURES
    summaries, regimes = [], []

    for target in TARGETS:
        for h in HORIZONS:
            print(f"\n=== Training {target} | {h}h Ahead ===")
            h_df = prepare_horizon_data(df, target, h)
            tr, va, te = split_by_target_time(h_df)
            print(f"    Train: {len(tr)} | Val: {len(va)} | Test: {len(te)}")

            # FIX nRMSE LEAKAGE: Compute norm_factor using ONLY the training set
            if target == "solar_ngi":
                norm = 1.0
            else:
                norm = float(tr[target].mean())

            # 1. Evaluate Persistence
            p_df = evaluate_by_regime(
                te.y_true.values, te.y_persist.values, te.target_season.values,
                y_persist=te.y_persist.values, norm_factor=norm,
                index=te.index  # Pass index for strict RRE
            )
            p_df["Model"] = "Persistence_24h"
            p_df["Target"] = target
            p_df["Horizon_h"] = h
            regimes.append(p_df)

            # 2. Train LightGBM
            print("    Training LightGBM...")
            model = lgb.LGBMRegressor(
                objective="regression", n_estimators=2000, learning_rate=0.03,
                num_leaves=63, colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
                random_state=RANDOM_SEED, n_jobs=-1, verbose=-1,
            )
            model.fit(
                tr[feats], tr.y_true,
                eval_set=[(va[feats], va.y_true)],
                eval_metric="rmse",
                callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
            )
            
            # 3. Predict and apply Physics post-processing
            preds = model.predict(te[feats])
            if target == "solar_ngi":
                preds = np.clip(preds, 0, 1.05)
                preds = np.where(te.target_daylight.values == 0, 0.0, preds)

            # 4. Evaluate LightGBM
            l_df = evaluate_by_regime(
                te.y_true.values, preds, te.target_season.values,
                y_persist=te.y_persist.values, norm_factor=norm,
                index=te.index  # Pass index for strict RRE
            )
            l_df["Model"] = "LightGBM"
            l_df["Target"] = target
            l_df["Horizon_h"] = h
            regimes.append(l_df)

            overall = l_df[l_df.Regime == "Overall"].iloc[0]
            print(f"  ---> Overall | RMSE: {overall.RMSE:.4f} | nRMSE: {overall['nRMSE_%']}% | RRE: {overall.RRE:.4f} | Skill: {overall.Skill_Score}")
            summaries.append(overall)

            # 5. Save Model & SHAP
            model.booster_.save_model(str(MODELS_DIR / f"lgbm_{target}_h{h}.txt"))
            _shap_plot(model, te[feats], target, h)

    # Save Results
    pd.DataFrame(summaries).to_csv(RESULTS_DIR / "baseline_summary.csv", index=False)
    pd.concat(regimes, ignore_index=True).to_csv(RESULTS_DIR / "regime_breakdown.csv", index=False)
    print(f"\n✅ All done! Saved CSV results and SHAP plots to the 'results/' folder.")


if __name__ == "__main__":
    run_baselines()