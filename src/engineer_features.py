"""Physics + calendar with extractable daylight-safe radiation imputation."""
import numpy as np
import pandas as pd
import holidays
import pvlib
from src.config import (
    PROCESSED_DIR, SOLAR_HUBS,
    MAX_WEATHER_GAP_HOURS, NASA_RADIATION_COLS,
)


def get_indian_season(month):
    if month in (12, 1, 2): return 0
    if month in (3, 4, 5):  return 1
    if month in (6, 7, 8, 9): return 2
    return 3


def impute_radiation_daylight_safe(series, night_mask, max_gap_hours=3):
    """
    Daylight-safe radiation imputation.

    - Nighttime NaN  → 0.0 (physical: no solar irradiance at night).
    - Daytime NaN    → forward-fill only from DAYTIME observations.
                       Nighttime zeros never leak into missing daytime values.
    - Forward-fill is bounded by max_gap_hours.
    """
    result = series.copy()
    night_mask = pd.Series(night_mask, index=series.index).astype(bool)

    result.loc[night_mask & result.isna()] = 0.0
    day_series = result.where(~night_mask)
    day_filled = day_series.ffill(limit=max_gap_hours)
    return result.where(result.notna(), day_filled)


def engineer_features():
    df = pd.read_parquet(PROCESSED_DIR / "aligned_grid_weather.parquet")

    print("Computing per-hub SZA...")
    times_ist = pd.DatetimeIndex(df.index).tz_localize("Asia/Kolkata") \
        if df.index.tz is None else pd.DatetimeIndex(df.index).tz_convert("Asia/Kolkata")
    solar_times = times_ist + pd.Timedelta(minutes=30)

    sza_w = np.zeros(len(df))
    daylight_w = np.zeros(len(df))
    for name, info in SOLAR_HUBS.items():
        solpos = pvlib.solarposition.get_solarposition(
            time=solar_times, latitude=info["lat"], longitude=info["lon"]
        )
        sza_h = solpos["zenith"].to_numpy()
        sza_w += sza_h * info["weight"]
        daylight_w += (sza_h < 88.0).astype(float) * info["weight"]

    df["SZA"] = sza_w
    df["daylight_fraction"] = daylight_w
    df["all_hubs_dark"] = (daylight_w < 0.05).astype(int)
    df["is_daylight"] = (daylight_w > 0.5).astype(int)

    print("Weather imputation (daylight-safe)...")
    radiation = [c for c in df.columns if c.startswith("ghi_")] + NASA_RADIATION_COLS
    night_mask = df["all_hubs_dark"] == 1
    for col in radiation:
        df[col] = impute_radiation_daylight_safe(
            df[col], night_mask, max_gap_hours=MAX_WEATHER_GAP_HOURS
        )

    for col in ["T2M", "RH2M", "WS10M"]:
        df[col] = df[col].ffill(limit=MAX_WEATHER_GAP_HOURS)

    # Precip is hourly accumulation. It is NOT forward-filled (which would
    # duplicate rainfall into subsequent hours). Missing hours are treated
    # as no reported rain, which is the conservative interpretation for
    # NASA POWER reanalysis. We also retain an explicit `precip_missing`
    # flag so downstream users can distinguish observed-from-imputed.
    df["precip_missing"] = df["PRECTOTCORR"].isna().astype(int)
    df["PRECTOTCORR"] = df["PRECTOTCORR"].fillna(0.0)

    eps = 1e-5
    df["cloud_attenuation_ratio"] = (
        df["ALLSKY_SFC_SW_DWN"] / (df["CLRSKY_SFC_SW_DWN"] + eps)
    ).clip(0, 1.2)

    df["pv_temperature_proxy_c"] = (
        df["T2M"] + ((45.0 - 20.0) / 800.0) * df["ALLSKY_SFC_SW_DWN"] - 0.5 * df["WS10M"]
    )

    print("Lags and ramps...")
    for lag in [1, 2, 3, 24, 168]:
        df[f"solar_ngi_lag_{lag}"] = df["solar_ngi"].shift(lag)
        df[f"net_load_lag_{lag}"] = df["net_load_mw"].shift(lag)
    df["solar_ramp_1h"] = df["solar_ngi"].shift(1) - df["solar_ngi"].shift(2)
    df["solar_ramp_3h"] = df["solar_ngi"].shift(1) - df["solar_ngi"].shift(4)
    df["kt_volatility_6h"] = df["ALLSKY_KT"].rolling(6, min_periods=6).std()

    hour = df.index.hour
    doy = df.index.dayofyear
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    df["indian_season"] = df.index.month.map(get_indian_season)
    df["is_sunday"] = (df.index.dayofweek == 6).astype(int)
    in_hol = holidays.India(years=range(2021, 2027))
    df["is_indian_holiday"] = pd.Index(df.index.date).isin(in_hol.keys()).astype(int)

    out = PROCESSED_DIR / "model_ready_dataset.parquet"
    df.to_parquet(out)

    total = len(df)
    train_mask = df.index <= pd.Timestamp("2023-12-31 23:00:00")
    train_complete = df[train_mask].dropna().shape[0]
    print(f"\n✅ {out} | shape={df.shape}")
    print(f"   Train-period rows: {train_mask.sum()}, complete after dropna: {train_complete}")


if __name__ == "__main__":
    engineer_features()