import numpy as np
import pandas as pd
import holidays
import pvlib
from src.config import PROCESSED_DIR


def get_indian_season(month: int) -> int:
    """0: Winter (Dec-Feb), 1: Summer (Mar-May), 2: Monsoon (Jun-Sep), 3: Post-Monsoon (Oct-Nov)"""
    if month in (12, 1, 2): return 0
    if month in (3, 4, 5):  return 1
    if month in (6, 7, 8, 9): return 2
    return 3


def engineer_features():
    print("Loading aligned dataset...")
    df = pd.read_parquet(PROCESSED_DIR / "aligned_grid_weather.parquet")

    # --- NEW: Clean weather NaNs BEFORE feature engineering ---
    # NASA POWER returns -999 (NaN) for solar irradiance at night. Nighttime irradiance is 0.
    for c in ["ALLSKY_SFC_SW_DWN", "CLRSKY_SFC_SW_DWN", "ALLSKY_KT"]:
        df[c] = df[c].fillna(0.0)
        
    # Fill other weather variables (no rain = 0, temp/humidity/wind forward fill)
    df["PRECTOTCORR"] = df["PRECTOTCORR"].fillna(0.0)
    weather_cols = ["T2M", "RH2M", "WS10M"] + [c for c in df.columns if c.startswith("ghi_")]
    df[weather_cols] = df[weather_cols].ffill().bfill()
    
    # Forward-fill capacity proxy (installed capacity grows, it doesn't drop to 0)
    df["solar_cap_proxy"] = df["solar_cap_proxy"].ffill()

        # Calculate SZA locally using pvlib
    # We use the approximate center of India (22.5, 79.0) for the weighted national average
    print("Calculating Solar Zenith Angle (SZA) locally...")
    solpos = pvlib.solarposition.get_solarposition(
        time=df.index, latitude=22.5, longitude=79.0
    )
    df["SZA"] = solpos["zenith"]
    # -----------------------------------------------------------

    # 1. Physics & PV Efficiency Features
    eps = 1e-5
    df["cloud_attenuation_ratio"] = (
        df["ALLSKY_SFC_SW_DWN"] / (df["CLRSKY_SFC_SW_DWN"] + eps)
    ).clip(0, 1.2)

    df["pv_cell_temp_c"] = (
        df["T2M"] + ((45.0 - 20.0) / 800.0) * df["ALLSKY_SFC_SW_DWN"] - 0.5 * df["WS10M"]
    )
    df["is_daylight"] = (df["SZA"] < 88.0).astype(int)

    # 2. Autoregressive Lags & Ramp Rates
    print("Generating lags and ramp rates...")
    for lag in [1, 2, 3, 24, 168]:
        df[f"solar_cuf_lag_{lag}"] = df["solar_cuf"].shift(lag)
        df[f"net_load_lag_{lag}"] = df["net_load_mw"].shift(lag)

    df["solar_ramp_1h"] = df["solar_cuf"].shift(1) - df["solar_cuf"].shift(2)
    df["solar_ramp_3h"] = df["solar_cuf"].shift(1) - df["solar_cuf"].shift(4)
    df["kt_volatility_6h"] = df["ALLSKY_KT"].rolling(6).std().fillna(0.0)

    # 3. Cyclical Time & Indian Calendar Regimes
    print("Generating calendar features...")
    hour = df.index.hour
    doy = df.index.dayofyear
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    df["indian_season"] = df.index.month.map(get_indian_season)
    df["is_sunday"] = (df.index.dayofweek == 6).astype(int)

    in_holidays = holidays.India(years=range(2021, 2027))
    df["is_indian_holiday"] = df.index.normalize().isin(in_holidays).astype(int)

    # 4. Final Drop
    print("Handling missing values...")
    # Only drop rows where the actual grid data is missing (Excel gaps)
    essential_cols = ["solar_mw", "demand_mw", "wind_mw"]
    df = df.dropna(subset=essential_cols)
    
    # Drop the initial rows that have NaN due to the 168h lag warm-up
    df = df.dropna().copy()
    
    out_path = PROCESSED_DIR / "model_ready_dataset.parquet"
    df.to_parquet(out_path)
    print(f"\n✅ Feature-engineered dataset saved to {out_path}")
    print(f"Shape: {df.shape}")


if __name__ == "__main__":
    engineer_features()