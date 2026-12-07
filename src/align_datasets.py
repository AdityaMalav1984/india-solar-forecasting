import pandas as pd
import numpy as np
from src.config import RAW_DIR, PROCESSED_DIR


def load_monthly_file(path):
    """Handles the 2021-2023 monthly files with 2-row headers and 5-min/10-sec data."""
    # Read top 3 rows to find where the column names are
    hdr = pd.read_excel(path, sheet_name="Sheet1", header=None, nrows=3)
    
    # Row 1 (index 1) contains our friendly names like 'ALL_IND_SOLAR|P'
    col_names = hdr.iloc[1].tolist()
    
    # Dynamically find the column indices
    solar_idx, wind_idx, demand_idx = None, None, None
    for i, name in enumerate(col_names):
        if pd.isna(name): continue
        name = str(name).strip()
        if "ALL_IND_SOLAR" in name: solar_idx = i
        elif "ALL_INDIA_WIND" in name: wind_idx = i
        elif "NLDC_DEMAND" in name: demand_idx = i
        
    if None in (solar_idx, wind_idx, demand_idx):
        raise ValueError(f"Missing columns in {path.name}")

    # Read the actual data, skipping the first 2 header rows
    df = pd.read_excel(path, sheet_name="Sheet1", header=None, skiprows=2)
    
    out = pd.DataFrame({
        "timestamp": pd.to_datetime(df[0], errors="coerce"), # Column 0 is Time
        "solar_mw": pd.to_numeric(df[solar_idx], errors="coerce"),
        "wind_mw": pd.to_numeric(df[wind_idx], errors="coerce"),
        "demand_mw": pd.to_numeric(df[demand_idx], errors="coerce"),
    }).dropna(subset=["timestamp"])
    
    return out


def load_combined_file(path):
    """Handles the 2024-2025 combined file with 1-row headers and hourly data."""
    df = pd.read_excel(path, sheet_name="Report")
    
    out = pd.DataFrame({
        # Crucial: dayfirst=True because this file uses DD-MM-YYYY format!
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
        
        # Route to the correct parser based on the file name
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
    
    # Clip negative solar noise at night to exactly 0.0
    grid["solar_mw"] = grid["solar_mw"].clip(lower=0.0)
    
    # Resample everything to strict hourly (label='left' means 00:00:00 captures 00:00-00:59)
    print("\nResampling all data to strict hourly intervals...")
    hourly = grid.resample("h", label="left", closed="left").mean()
    
    # Interpolate short gaps (up to 3 hours) caused by resampling or missing data
    for c in ["solar_mw", "wind_mw", "demand_mw"]:
        hourly[c] = hourly[c].interpolate(method="time", limit=3)
        
    print("Merging with NASA POWER Weather data...")
    weather = pd.read_parquet(PROCESSED_DIR / "nasa_power_weighted_ist.parquet")
    
    # Inner join (keeps only timestamps where BOTH grid and weather exist)
    merged = hourly.join(weather, how="inner")
    
    # Target derivation
    merged["net_load_mw"] = merged["demand_mw"] - merged["solar_mw"] - merged["wind_mw"]
    
    # Capacity proxy (30-day trailing 99th percentile, NO forward/backward fill to prevent leakage)
    merged["solar_cap_proxy"] = (
        merged["solar_mw"]
        .rolling(window=24 * 30, min_periods=24 * 7)
        .quantile(0.99)
    )
    
    # Normalized target (0.0 to 1.0) representing Capacity Utilization Factor
    merged["solar_cuf"] = (
        merged["solar_mw"] / (merged["solar_cap_proxy"] + 1e-6)
    ).clip(0, 1.05)
    
    # Save
    out_path = PROCESSED_DIR / "aligned_grid_weather.parquet"
    merged.to_parquet(out_path)
    
    print(f"\n✅ Aligned dataset saved to {out_path}")
    print(f"Shape: {merged.shape}")
    print(f"Date Range: {merged.index.min()} to {merged.index.max()}")


if __name__ == "__main__":
    align_and_clean()