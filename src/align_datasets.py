import pandas as pd
import numpy as np
from src.config import RAW_DIR, PROCESSED_DIR


def load_monthly_file(path):
    """Handles the 2021-2023 monthly files with 2-row headers and 5-min/10-sec data."""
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
    
    out = pd.DataFrame({
        "timestamp": pd.to_datetime(df[0], errors="coerce"),
        "solar_mw": pd.to_numeric(df[solar_idx], errors="coerce"),
        "wind_mw": pd.to_numeric(df[wind_idx], errors="coerce"),
        "demand_mw": pd.to_numeric(df[demand_idx], errors="coerce"),
    }).dropna(subset=["timestamp"])
    
    return out


def load_combined_file(path):
    """Handles the 2024-2025 combined file with 1-row headers and hourly data."""
    df = pd.read_excel(path, sheet_name="Report")
    
    out = pd.DataFrame({
        "timestamp": pd.to_datetime(df["Timestamp"], dayfirst=True, errors="coerce"),
        "solar_mw": pd.to_numeric(df["Solar (MW)"], errors="coerce"),
        "wind_mw": pd.to_numeric(df["Wind (MW)"], errors="coerce"),
        "demand_mw": pd.to_numeric(df["Demand (MW)"], errors="coerce"),
    }).dropna(subset=["timestamp"])
    
    return out


def align_and_clean():
    files = sorted(RAW_DIR.glob("*.xlsx"))
    frames = []
    
    print("Loading Excel files...")
    for p in files:
        if p.name.startswith("~$"): continue
        if "2024" in p.name:
            df = load_combined_file(p)
        else:
            df = load_monthly_file(p)
        frames.append(df)
        print(f"  - Loaded {p.name}: {len(df)} rows")

    # Combine all months into one dataframe
    grid = pd.concat(frames).sort_values("timestamp")
    grid = grid.set_index("timestamp")
    grid = grid[~grid.index.duplicated(keep="first")]
    grid["solar_mw"] = grid["solar_mw"].clip(lower=0.0)
    
    print("\nResampling all data to strict hourly intervals...")
    hourly = grid.resample("h", label="left", closed="left").mean()
    
    # --- ISSUE F FIX: FORCE STRICT HOURLY CONTINUITY ---
    # This inserts NaNs for missing hours, preventing artificial shifts
    hourly = hourly.asfreq("h")
    
    # Interpolate short gaps (up to 3 hours)
    for c in ["solar_mw", "wind_mw", "demand_mw"]:
        hourly[c] = hourly[c].interpolate(method="time", limit=3)
        
    # Drop remaining large gaps
    initial_len = len(hourly)
    hourly = hourly.dropna(subset=["solar_mw", "demand_mw", "wind_mw"])
    print(f"  - Dropped {initial_len - len(hourly)} rows due to unrecoverable data gaps.")
    # ----------------------------------------------------

    print("Merging with NASA POWER Weather data...")
    weather = pd.read_parquet(PROCESSED_DIR / "nasa_power_weighted_ist.parquet")
    
    # --- ISSUE A FIX: TIMEZONE INTERVAL ALIGNMENT ---
    # Ensure weather is in IST (in case fetch_nasa_power was updated to leave it in UTC)
    if weather.index.tz is None:
        # If it's naive, we assume it's UTC from the fetch script and convert to IST
        weather.index = weather.index.tz_localize("UTC").tz_convert("Asia/Kolkata").tz_localize(None)
        # Shift by 30 mins to align NASA's :00 intervals with Grid-India's hour-start
        weather.index = (weather.index + pd.Timedelta(minutes=30)).floor("h")
    # ------------------------------------------------

    # Inner join (keeps only timestamps where BOTH grid and weather exist)
    merged = hourly.join(weather, how="inner")
    
    # ISSUE D FIX: Correct True Net-Load Definition
    merged["net_load_mw"] = merged["demand_mw"] - merged["solar_mw"] - merged["wind_mw"]
    
    # Capacity proxy (30-day trailing 99th percentile, NO backward fill)
    merged["solar_cap_proxy"] = (
        merged["solar_mw"]
        .rolling(window=24 * 30, min_periods=24 * 7)
        .quantile(0.99)
    )
    
    # Normalized target (Normalized Generation Index)
    merged["solar_cuf"] = (
        merged["solar_mw"] / (merged["solar_cap_proxy"] + 1e-6)
    ).clip(0, 1.05)
    
    out_path = PROCESSED_DIR / "aligned_grid_weather.parquet"
    merged.to_parquet(out_path)
    
    print(f"\n✅ Aligned dataset saved to {out_path}")
    print(f"Shape: {merged.shape}")
    print(f"Date Range: {merged.index.min()} to {merged.index.max()}")


if __name__ == "__main__":
    align_and_clean()