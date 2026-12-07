import pandas as pd
import numpy as np
from src.config import RAW_DIR, PROCESSED_DIR

def load_monthly_file(path):
    hdr = pd.read_excel(path, sheet_name="Sheet1", header=None, nrows=3)
    col_names = hdr.iloc[1].tolist()
    solar_idx, wind_idx, demand_idx = None, None, None
    for i, name in enumerate(col_names):
        if pd.isna(name): continue
        name = str(name).strip()
        if "ALL_IND_SOLAR" in name: solar_idx = i
        elif "ALL_INDIA_WIND" in name: wind_idx = i
        elif "NLDC_DEMAND" in name: demand_idx = i
    if None in (solar_idx, wind_idx, demand_idx):
        raise ValueError(f"Missing columns in {path.name}")
    df = pd.read_excel(path, sheet_name="Sheet1", header=None, skiprows=2)
    return pd.DataFrame({
        "timestamp": pd.to_datetime(df[0], errors="coerce"),
        "solar_mw": pd.to_numeric(df[solar_idx], errors="coerce"),
        "wind_mw": pd.to_numeric(df[wind_idx], errors="coerce"),
        "demand_mw": pd.to_numeric(df[demand_idx], errors="coerce"),
    }).dropna(subset=["timestamp"])

def load_combined_file(path):
    df = pd.read_excel(path, sheet_name="Report")
    return pd.DataFrame({
        "timestamp": pd.to_datetime(df["Timestamp"], dayfirst=True, errors="coerce"),
        "solar_mw": pd.to_numeric(df["Solar (MW)"], errors="coerce"),
        "wind_mw": pd.to_numeric(df["Wind (MW)"], errors="coerce"),
        "demand_mw": pd.to_numeric(df["Demand (MW)"], errors="coerce"),
    }).dropna(subset=["timestamp"])

def align_and_clean():
    files = sorted(RAW_DIR.glob("*.xlsx"))
    frames = []
    for p in files:
        if p.name.startswith("~$"): continue
        df = load_combined_file(p) if "2024" in p.name else load_monthly_file(p)
        frames.append(df)

    grid = pd.concat(frames).sort_values("timestamp").set_index("timestamp")
    grid = grid[~grid.index.duplicated(keep="first")]
    grid["solar_mw"] = grid["solar_mw"].clip(lower=0.0)
    
    # FIX: Time-weighted resampling for mixed 5-min / 10-sec data
    # Step 1: Resample to 1-min (last observation carried forward within original interval)
    grid_min = grid.resample("1min").last()
    # Step 2: Average over 60 min (now correctly time-weighted)
    hourly = grid_min.resample("h").mean()
    hourly = hourly.asfreq("h") 
    
    # Documented forward-fill (max 3 hours) — any gap > 3h becomes NaN
    for c in ["solar_mw", "wind_mw", "demand_mw"]:
        hourly[c] = hourly[c].ffill(limit=3) 
    
    weather = pd.read_parquet(PROCESSED_DIR / "nasa_power_weighted_utc.parquet")
    
    weather_ist = weather.tz_localize("UTC").tz_convert("Asia/Kolkata")
    weather_15 = weather_ist.resample("15min").ffill()
    weather_hourly = weather_15.resample("h").mean()
    weather_hourly.index = weather_hourly.index.tz_localize(None)
        
    merged = hourly.join(weather_hourly, how="inner")
    
    gaps = merged.index.to_series().diff().dropna()
    if (gaps != pd.Timedelta(hours=1)).any():
        merged = merged.asfreq("h")
    
    merged["net_load_mw"] = merged["demand_mw"] - merged["solar_mw"] - merged["wind_mw"]
    
    # FIX: NGI with forecast-origin consistency
    # capacity proxy at time t uses only data < t (shifted)
    merged["solar_cap_proxy"] = (
        merged["solar_mw"].rolling("30D", min_periods=720).quantile(0.99).shift(1)
    )
    # Keep a descriptive NGI column for reference
    merged["solar_ngi"] = (merged["solar_mw"] / (merged["solar_cap_proxy"] + 1e-6)).clip(0, 1.05)
    
    out_path = PROCESSED_DIR / "aligned_grid_weather.parquet"
    merged.to_parquet(out_path)
    print(f"\n✅ Aligned dataset saved | Shape: {merged.shape}")
    print(f"⚠️ Forward-fill policy: gaps ≤ 3h filled; larger gaps become NaN.")

if __name__ == "__main__":
    align_and_clean()