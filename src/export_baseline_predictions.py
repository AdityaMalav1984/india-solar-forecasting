"""Export test-set predictions from the existing saved LightGBM Booster files.

No model is retrained. Feature construction, target alignment, splits, and the
nighttime correction mirror src/train_baselines.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb

from src.config import PROCESSED_DIR, MODELS_DIR, RESULTS_DIR, TRAIN_END, VAL_END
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
FEATURES = PAST_FEATURES + ORACLE_FUTURE_FEATURES


def prepare_horizon_data(df: pd.DataFrame, target: str, horizon: int) -> pd.DataFrame:
    """Same row/target construction used by src/train_baselines.py."""
    x_past = df[PAST_FEATURES]
    x_future = df[ORACLE_FUTURE_FEATURES].shift(-horizon)
    data = pd.concat([x_past, x_future], axis=1)

    if target == "solar_ngi":
        data["y_true"] = make_origin_aligned_ngi_target(
            df["solar_mw"], df["solar_cap_proxy"], horizon
        )
        data["y_persist"] = normalize_generation_mw_to_ngi(
            df["solar_mw"], df["solar_cap_proxy"]
        )
        data["y_snaive"] = normalize_generation_mw_to_ngi(
            df["solar_mw"].shift(24 - horizon), df["solar_cap_proxy"]
        )
    else:
        data["y_true"] = df[target].shift(-horizon)
        data["y_persist"] = df[target]
        data["y_snaive"] = df[target].shift(24 - horizon)

    data["target_season"] = df["indian_season"].shift(-horizon)
    data["target_dark"] = df["all_hubs_dark"].shift(-horizon)
    data["target_time"] = data.index + pd.Timedelta(hours=horizon)
    return data.dropna()


def split_by_target_time(data: pd.DataFrame):
    train_end = pd.Timestamp(TRAIN_END)
    val_end = pd.Timestamp(VAL_END)
    train = data[data.target_time <= train_end]
    val = data[(data.target_time > train_end) & (data.target_time <= val_end)]
    test = data[data.target_time > val_end]
    if train.empty or val.empty or test.empty:
        raise ValueError("A train/validation/test split is empty; check data and split dates.")
    return train, val, test


def main() -> None:
    data_path = PROCESSED_DIR / "model_ready_dataset.parquet"
    if not data_path.exists():
        raise FileNotFoundError(f"Missing processed dataset: {data_path}")

    df = pd.read_parquet(data_path)
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("model_ready_dataset.parquet must have a DatetimeIndex")

    output_rows = []
    summary_rows = []

    for target in TARGETS:
        for horizon in HORIZONS:
            model_path = MODELS_DIR / f"lgbm_{target}_h{horizon}.txt"
            if not model_path.exists():
                raise FileNotFoundError(f"Missing trained model: {model_path}")

            horizon_data = prepare_horizon_data(df, target, horizon)
            train, _, test = split_by_target_time(horizon_data)

            booster = lgb.Booster(model_file=str(model_path))
            model_features = booster.feature_name()
            if len(model_features) != booster.num_feature():
                raise RuntimeError(f"Unexpected feature metadata in {model_path}")
            missing = sorted(set(model_features) - set(test.columns))
            if missing:
                raise ValueError(f"Missing model features for {model_path.name}: {missing}")
            if len(model_features) != len(FEATURES):
                raise ValueError(
                    f"Expected {len(FEATURES)} training features but {model_path.name} "
                    f"contains {len(model_features)}"
                )

            prediction = booster.predict(test[model_features])
            persistence = test["y_persist"].to_numpy(dtype=float).copy()
            seasonal_naive = test["y_snaive"].to_numpy(dtype=float).copy()

            if target == "solar_ngi":
                prediction = np.clip(prediction, 0.0, 1.05)
                dark = test["target_dark"].to_numpy(dtype=int) == 1
                prediction = np.where(dark, 0.0, prediction)
                persistence = np.where(dark, 0.0, persistence)
                seasonal_naive = np.where(dark, 0.0, seasonal_naive)
                norm_factor = 1.0
            else:
                norm_factor = float(train["y_true"].abs().mean())
                if not np.isfinite(norm_factor) or norm_factor <= 0:
                    raise ValueError(f"Invalid net-load normalization for {horizon}h")

            frame = pd.DataFrame({
                "origin_time": test.index,
                "target_time": pd.to_datetime(test["target_time"].values),
                "Target": target,
                "Horizon_h": horizon,
                "target_season": test["target_season"].astype(int).to_numpy(),
                "target_dark": test["target_dark"].astype(int).to_numpy(),
                "y_true": test["y_true"].to_numpy(dtype=float),
                "pred_lgbm": np.asarray(prediction, dtype=float),
                "pred_persistence": persistence,
                "pred_seasonal_naive": seasonal_naive,
                "norm_factor": norm_factor,
            })
            output_rows.append(frame)
            summary_rows.append({
                "Target": target,
                "Horizon_h": horizon,
                "N_test": len(test),
                "N_features": len(model_features),
                "first_origin": test.index.min(),
                "last_origin": test.index.max(),
                "model_file": model_path.name,
            })
            print(f"{target:12s} {horizon:2d}h: exported {len(test)} rows")

    predictions = pd.concat(output_rows, ignore_index=True)
    out_path = RESULTS_DIR / "baseline_test_predictions.csv"
    predictions.to_csv(out_path, index=False)
    pd.DataFrame(summary_rows).to_csv(RESULTS_DIR / "baseline_prediction_export_summary.csv", index=False)
    print(f"\nSaved: {out_path}")
    print(f"Total prediction rows: {len(predictions):,}")


if __name__ == "__main__":
    main()
