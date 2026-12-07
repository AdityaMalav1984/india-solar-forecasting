"""Physics + calendar features with documented imputation policy."""
import numpy as np
import pandas as pd
import holidays
import pvlib
from src.config import PROCESSED_DIR, SOLAR_HUBS, MAX_WEATHER_GAP_HOURS


def get_indian_season(month):
    if month in (12, 1, 2): return 0
    if month in (3, 4, 5):  return 1
    if month in (6, 7, 8, 9): return 2
    return 3


def engineer_features():
    print("Loading aligned dataset...")
    df = pd.read_parquet(PROCESSED_DIR / "aligned_grid_weather.parquet")

    # Multi-hub SZA and daylight fraction (weighted per-hub, not averaged then thresholded)
    print("Computing per-hub solar geometry...")
    times_ist = pd.DatetimeIndex(df.index).tz_localize("Asia/Kolkata") \
        if df.index.tz is None else pd.DatetimeIndex(df.index).tz_convert("Asia/Kolkata")
    solar_times = times_ist + pd.Timedelta(minutes=30)  # midpoint of hour

    sza_weighted = np.zeros(len(df))
    daylight_weighted = np.zeros(len(df))
    for name, info in SOLAR_HUBS.items():
        solpos = pvlib.solarposition.get_solarposition(
            time=solar_times, latitude=info["lat"], longitude=info["lon"]
        )
        sza_hub = solpos["zenith"].to_numpy()
        daylight_hub = (sza_hub < 88.0).astype(float)
        sza_weighted += sza_hub * info["weight"]
        daylight_weighted += daylight_hub * info["weight"]

    df["SZA"] = sza_weighted
    df["daylight_fraction"] = daylight_weighted
    # Fleet considered fully dark when no hub has meaningful daylight
    df["all_hubs_dark"] = (daylight_weighted < 0.05).astype(int)

    # Nighttime irradiance = 0.0 (physics); daytime: causal ffill only
    print("Applying weather imputation policy...")
    ghi_cols = [c for c in df.columns if c.startswith("ghi_")]
    radiation = ghi_cols + ["ALLSKY_SFC_SW_DWN", "CLRSKY_SFC_SW_DWN", "ALLSKY_KT"]
    night_mask = df["all_hubs_dark"] == 1
    for col in radiation:
        df.loc[night_mask & df[col].isna(), col] = 0.0
        df[col] = df[col].ffill(limit=MAX_WEATHER_GAP_HOURS)

    for col in ["T2M", "RH2M", "WS10M", "PRECTOTCORR"]:
        df[col] = df[col].ffill(limit=MAX_WEATHER_GAP_HOURS)

    # Physics
    eps = 1e-5
    df["cloud_attenuation_ratio"] = (
        df["ALLSKY_SFC_SW_DWN"] / (df["CLRSKY_SFC_SW_DWN"] + eps)
    ).clip(0, 1.2)

    # Custom Ross/Sandia PV temperature proxy (NOT pvlib NOCT model)
    # Formula: T_cell = T_amb + (NOCT-20)/800 * G - k_w * wind
    # Parameters assumed: NOCT=45°C, k_w=0.5 W/(m²·°C) as empirical proxy.
    df["pv_temperature_proxy_c"] = (
        df["T2M"] + ((45.0 - 20.0) / 800.0) * df["ALLSKY_SFC_SW_DWN"] - 0.5 * df["WS10M"]
    )
    df["is_daylight"] = (df["daylight_fraction"] > 0.5).astype(int)  # majority daylight

    # Lags on NGI and net load (row-wise NGI = historical context for feature)
    print("Lags and ramps...")
    for lag in [1, 2, 3, 24, 168]:
        df[f"solar_ngi_lag_{lag}"] = df["solar_ngi"].shift(lag)
        df[f"net_load_lag_{lag}"] = df["net_load_mw"].shift(lag)
    df["solar_ramp_1h"] = df["solar_ngi"].shift(1) - df["solar_ngi"].shift(2)
    df["solar_ramp_3h"] = df["solar_ngi"].shift(1) - df["solar_ngi"].shift(4)
    # Volatility: leave NaN during warm-up (no artificial zeros)
    df["kt_volatility_6h"] = df["ALLSKY_KT"].rolling(6, min_periods=6).std()

    # Calendar
    hour = df.index.hour; doy = df.index.dayofyear
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    df["indian_season"] = df.index.month.map(get_indian_season)
    df["is_sunday"] = (df.index.dayofweek == 6).astype(int)
    in_holidays = holidays.India(years=range(2021, 2027))
    df["is_indian_holiday"] = pd.Index(df.index.date).isin(in_holidays.keys()).astype(int)

    # NO dropna here - preserve full hourly index for LightGBM shift(-h) semantics
    out = PROCESSED_DIR / "model_ready_dataset.parquet"
    df.to_parquet(out)
    print(f"\n✅ {out} | shape={df.shape}")
    print(f"   NaN cells (preserved for policy): {int(df.isna().sum().sum())}")


if __name__ == "__main__":
    engineer_features()