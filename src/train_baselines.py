"""LightGBM + Persistence/Seasonal-Naive, all with dark-hub constraint applied to predictions."""
import numpy as np
import pandas as pd
import lightgbm as lgb
import shap
import matplotlib.pyplot as plt

from src.config import PROCESSED_DIR, MODELS_DIR, RESULTS_DIR, TRAIN_END, VAL_END, RANDOM_SEED
from src.evaluate import evaluate_by_regime
from src.preflight import assert_splits_nonempty, assert_features_present
from src.targets import make_origin_aligned_ngi_target, normalize_generation_mw_to_ngi

HORIZONS = [1, 6, 24]
TARGETS = ["solar_ngi", "net_load_mw"]

PAST_FEATURES = [
    "solar_ngi_lag_1", "solar_ngi_lag_2", "solar_ngi_lag_3",
    "solar_ngi_lag_24", "solar_ngi_lag_168",
    "net_load_lag_1", "net_load_lag_2", "net_load_lag_3",
    "net_load_lag_24", "net_load_lag_168",
    "solar_ramp_1h", "solar_ramp_3h", "kt_volatility_6h",
]
ORACLE_FUTURE_FEATURES = [
    "ALLSKY_SFC_SW_DWN", "CLRSKY_SFC_SW_DWN", "ALLSKY_KT", "SZA",
    "T2M", "RH2M", "WS10M", "PRECTOTCORR",
    "ghi_bhadla_rj", "ghi_khavda_gj", "ghi_pavagada_ka",
    "ghi_rewa_mp", "ghi_kurnool_ap",
    "cloud_attenuation_ratio", "pv_temperature_proxy_c",
    "is_daylight", "daylight_fraction",
    "hour_sin", "hour_cos", "doy_sin", "doy_cos",
    "indian_season", "is_sunday", "is_indian_holiday",
]


def prepare_horizon_data(df, target, h):
    X_past = df[PAST_FEATURES]
    X_future = df[ORACLE_FUTURE_FEATURES].shift(-h)
    data = pd.concat([X_past, X_future], axis=1)

    if target == "solar_ngi":
        data["y_true"] = make_origin_aligned_ngi_target(
            df["solar_mw"], df["solar_cap_proxy"], h
        )
        data["y_persist"] = normalize_generation_mw_to_ngi(
            df["solar_mw"], df["solar_cap_proxy"]
        )
        data["y_snaive"] = normalize_generation_mw_to_ngi(
            df["solar_mw"].shift(24 - h), df["solar_cap_proxy"]
        )
    else:
        data["y_true"]    = df[target].shift(-h)
        data["y_persist"] = df[target]
        data["y_snaive"]  = df[target].shift(24 - h)

    data["target_season"]   = df["indian_season"].shift(-h)
    data["target_dark"]     = df["all_hubs_dark"].shift(-h)
    data["target_time"]     = data.index + pd.Timedelta(hours=h)
    return data.dropna()


def split_by_target_time(h_df):
    te, ve = pd.Timestamp(TRAIN_END), pd.Timestamp(VAL_END)
    return (h_df[h_df.target_time <= te],
            h_df[(h_df.target_time > te) & (h_df.target_time <= ve)],
            h_df[h_df.target_time > ve])


def _shap_plot(model, X, target, h):
    smp = X.sample(n=min(1000, len(X)), random_state=RANDOM_SEED)
    sv = shap.TreeExplainer(model).shap_values(smp)
    plt.figure(figsize=(10, 6))
    shap.summary_plot(sv, smp, max_display=15, show=False)
    plt.title(f"SHAP — {target} ({h}h)")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"shap_{target}_h{h}.png", dpi=300, bbox_inches="tight")
    plt.close()


def run_baselines():
    df = pd.read_parquet(PROCESSED_DIR / "model_ready_dataset.parquet")
    feats = PAST_FEATURES + ORACLE_FUTURE_FEATURES
    assert_features_present(df, feats)
    summaries, regimes = [], []

    for target in TARGETS:
        for h in HORIZONS:
            print(f"\n=== {target} | {h}h ===")
            h_df = prepare_horizon_data(df, target, h)
            tr, va, te = split_by_target_time(h_df)
            assert_splits_nonempty(tr, va, te)

            norm = 1.0 if target == "solar_ngi" else float(tr["y_true"].abs().mean())

            # Persistence & Seasonal-Naive: SAME all_hubs_dark constraint as LightGBM/TFT
            for name, col in [
                ("Persistence", "y_persist"),
                ("Seasonal_Naive", "y_snaive"),
            ]:
                baseline_pred = te[col].to_numpy(dtype=float).copy()
                if target == "solar_ngi":
                    baseline_pred = np.where(
                        te["target_dark"].to_numpy() == 1, 0.0, baseline_pred
                    )
                b = evaluate_by_regime(
                    te.y_true.values,
                    baseline_pred,
                    te.target_season.values,
                    y_persist=None,
                    norm_factor=norm,
                    index=te.index,
                )
                b["Model"] = name
                b["Target"] = target
                b["Horizon_h"] = h
                regimes.append(b)

            # LightGBM
            model = lgb.LGBMRegressor(
                objective="regression", n_estimators=2000, learning_rate=0.03,
                num_leaves=63, colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
                random_state=RANDOM_SEED, n_jobs=-1, verbose=-1,
            )
            model.fit(
                tr[feats], tr.y_true,
                eval_set=[(va[feats], va.y_true)], eval_metric="rmse",
                callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
            )
            preds = model.predict(te[feats])
            if target == "solar_ngi":
                preds = np.clip(preds, 0, 1.05)
                preds = np.where(te.target_dark.values == 1, 0.0, preds)

            # FIX: Constrain persistence reference used for skill score
            persist_for_skill = te["y_persist"].to_numpy(dtype=float).copy()
            if target == "solar_ngi":
                persist_for_skill = np.where(
                    te["target_dark"].to_numpy() == 1, 0.0, persist_for_skill
                )

            l_df = evaluate_by_regime(
                te.y_true.to_numpy(),
                preds,
                te.target_season.to_numpy(),
                y_persist=persist_for_skill,
                norm_factor=norm,
                index=te.index,
            )
            l_df["Model"] = "LightGBM"
            l_df["Target"] = target
            l_df["Horizon_h"] = h
            regimes.append(l_df)

            ov = l_df[l_df.Regime == "Overall"].iloc[0]
            print(f"  RMSE={ov.RMSE} nRMSE={ov['nRMSE_%']}% RRE={ov.RRE} "
                  f"Skill={ov.Skill_Score} N={ov.N}")
            summaries.append(ov)

            model.booster_.save_model(str(MODELS_DIR / f"lgbm_{target}_h{h}.txt"))
            _shap_plot(model, te[feats], target, h)

    pd.DataFrame(summaries).to_csv(RESULTS_DIR / "baseline_summary.csv", index=False)
    pd.concat(regimes, ignore_index=True).to_csv(RESULTS_DIR / "regime_breakdown.csv", index=False)
    print(f"\n✅ Saved to {RESULTS_DIR}")


if __name__ == "__main__":
    run_baselines()