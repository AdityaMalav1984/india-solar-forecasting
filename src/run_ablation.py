"""Ablation using shared NGI helpers and identical rows across A/B/C."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from src.config import PROCESSED_DIR, RESULTS_DIR, TRAIN_END, VAL_END, RANDOM_SEED
from src.evaluate import compute_metrics
from src.preflight import assert_splits_nonempty, assert_identical_ablation
from src.targets import make_origin_aligned_ngi_target, normalize_generation_mw_to_ngi

HORIZONS = [1, 6, 24]
TARGET = "solar_ngi"

LAG_PAST = [
    "solar_ngi_lag_1", "solar_ngi_lag_2", "solar_ngi_lag_3",
    "solar_ngi_lag_24", "solar_ngi_lag_168",
    "net_load_lag_1", "net_load_lag_24", "net_load_lag_168",
]
CAL_FUT = [
    "hour_sin", "hour_cos", "doy_sin", "doy_cos",
    "indian_season", "is_sunday", "is_indian_holiday", "is_daylight",
]
WX_FUT = [
    "ALLSKY_SFC_SW_DWN", "CLRSKY_SFC_SW_DWN", "ALLSKY_KT", "SZA",
    "T2M", "RH2M", "WS10M", "PRECTOTCORR",
    "ghi_bhadla_rj", "ghi_khavda_gj", "ghi_pavagada_ka",
    "ghi_rewa_mp", "ghi_kurnool_ap",
]
PHYS_PAST = ["solar_ramp_1h", "solar_ramp_3h", "kt_volatility_6h"]
PHYS_FUT  = ["cloud_attenuation_ratio", "pv_temperature_proxy_c"]

CONFIGS = {
    "A_Lag_Only":           {"past": LAG_PAST,             "future": CAL_FUT},
    "B_Lag_Weather":        {"past": LAG_PAST,             "future": CAL_FUT + WX_FUT},
    "C_Lag_Weather_Physics":{"past": LAG_PAST + PHYS_PAST, "future": CAL_FUT + WX_FUT + PHYS_FUT},
}


def run_ablation():
    df = pd.read_parquet(PROCESSED_DIR / "model_ready_dataset.parquet")
    rows = []

    for h in HORIZONS:
        print(f"\n=== Ablation {h}h ===")

        all_past = sorted({f for c in CONFIGS.values() for f in c["past"]})
        all_fut  = sorted({f for c in CONFIGS.values() for f in c["future"]})

        base = pd.DataFrame(index=df.index)
        base["y_true"] = make_origin_aligned_ngi_target(
            df["solar_mw"], df["solar_cap_proxy"], h
        )
        base["y_persist"] = normalize_generation_mw_to_ngi(
            df["solar_mw"], df["solar_cap_proxy"]
        )
        base["target_dark"] = df["all_hubs_dark"].shift(-h)
        base["target_time"] = base.index + pd.Timedelta(hours=h)
        for f in all_past: base[f] = df[f]
        for f in all_fut:  base[f] = df[f].shift(-h)
        base = base.dropna()

        te_b, ve_b = pd.Timestamp(TRAIN_END), pd.Timestamp(VAL_END)
        tr = base[base.target_time <= te_b]
        va = base[(base.target_time > te_b) & (base.target_time <= ve_b)]
        te = base[base.target_time > ve_b]
        assert_splits_nonempty(tr, va, te)

        config_views = []
        base_nrmse = None
        for name, cfg in CONFIGS.items():
            fc = cfg["past"] + cfg["future"]
            config_views.append(base[fc + ["y_true"]].copy())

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
            p = model.predict(te[fc])
            p = np.clip(p, 0, 1.05)
            p = np.where(te.target_dark.values == 1, 0.0, p)

            m = compute_metrics(te.y_true.values, p, te.y_persist.values,
                                norm_factor=1.0, index=te.index)
            if base_nrmse is None: base_nrmse = m["nRMSE_%"]
            rows.append({
                "Horizon_h": h, "Config": name, "Num_Features": len(fc),
                "RMSE": m["RMSE"], "nRMSE_%": m["nRMSE_%"],
                "Delta_nRMSE_%": round(m["nRMSE_%"] - base_nrmse, 2),
                "RRE": m["RRE"], "Skill_Score": m["Skill_Score"], "N": m["N"],
            })
            print(f"  {name:22s} nRMSE={m['nRMSE_%']:.2f}% Δ={rows[-1]['Delta_nRMSE_%']:+.2f}%")

        assert_identical_ablation(config_views)

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / f"ablation_table_{TARGET}.csv", index=False)
    print(f"\n✅ Saved to {RESULTS_DIR}")


if __name__ == "__main__":
    run_ablation()
    