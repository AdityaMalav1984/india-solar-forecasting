import numpy as np
import pandas as pd
import holidays
import pvlib
from src.config import PROCESSED_DIR, SOLAR_HUBS

def get_indian_season(month: int) -> int:
    if month in (12, 1, 2): return 0
    if month in (3, 4, 5):  return 1
    if month in (6, 7, 8, 9): return 2
    return 3

def engineer_features():
    df = pd.read_parquet(PROCESSED_DIR / "aligned_grid_weather.parquet")

    times_ist = pd.DatetimeIndex(df.index)
    if times_ist.tz is None: times_ist = times_ist.tz_localize("Asia/Kolkata")
    else: times_ist = times_ist.tz_convert("Asia/Kolkata")
    solar_times = times_ist + pd.Timedelta(minutes=30)

    # FIX: Compute weighted SZA across all 5 hub coordinates
    print("Calculating weighted multi-hub SZA...")
    sza_weighted = np.zeros(len(solar_times))
    for name, info in SOLAR_HUBS.items():
        solpos = pvlib.solarposition.get_solarposition(
            time=solar_times, latitude=info["lat"], longitude=info["lon"]
        )
        sza_weighted += solpos["zenith"].to_numpy() * info["weight"]
    df["SZA"] = sza_weighted

    ghi_cols = [c for c in df.columns if c.startswith("ghi_")]
    night_mask = df["SZA"] >= 90
    for col in ghi_cols + ["ALLSKY_SFC_SW_DWN", "CLRSKY_SFC_SW_DWN", "ALLSKY_KT"]:
        df.loc[night_mask & df[col].isna(), col] = 0.0
        df[col] = df[col].ffill(limit=3)
        
    df["PRECTOTCORR"] = df["PRECTOTCORR"].ffill(limit=3)
    df[["T2M", "RH2M", "WS10M"]] = df[["T2M", "RH2M", "WS10M"]].ffill(limit=3)

    eps = 1e-5
    df["cloud_attenuation_ratio"] = (df["ALLSKY_SFC_SW_DWN"] / (df["CLRSKY_SFC_SW_DWN"] + eps)).clip(0, 1.2)
    
    # FIX: Documented as custom Ross/Sandia proxy (not pvlib NOCT model)
    # Reference: Ross (1976), Sandia PV Array Performance Model
    df["pv_cell_temp_c"] = df["T2M"] + ((45.0 - 20.0) / 800.0) * df["ALLSKY_SFC_SW_DWN"] - 0.5 * df["WS10M"]
    df["is_daylight"] = (df["SZA"] < 88.0).astype(int)

    for lag in [1, 2, 3, 24, 168]:
        df[f"solar_ngi_lag_{lag}"] = df["solar_ngi"].shift(lag)
        df[f"net_load_lag_{lag}"] = df["net_load_mw"].shift(lag)
        
    df["solar_ramp_1h"] = df["solar_ngi"].shift(1) - df["solar_ngi"].shift(2)
    df["solar_ramp_3h"] = df["solar_ngi"].shift(1) - df["solar_ngi"].shift(4)
    df["kt_volatility_6h"] = df["ALLSKY_KT"].rolling(6).std().fillna(0.0)

    hour = df.index.hour
    doy = df.index.dayofyear
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    
    df["indian_season"] = df.index.month.map(get_indian_season)
    df["is_sunday"] = (df.index.dayofweek == 6).astype(int)
    in_holidays = holidays.India(years=range(2021, 2027))
    df["is_indian_holiday"] = pd.Index(df.index.date).isin(in_holidays.keys()).astype(int)

    out_path = PROCESSED_DIR / "model_ready_dataset.parquet"
    df.to_parquet(out_path)
    print(f"\n✅ Feature-engineered dataset saved | Shape: {df.shape}")

if __name__ == "__main__":
    engineer_features()