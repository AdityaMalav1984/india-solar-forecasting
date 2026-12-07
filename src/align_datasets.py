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


def validate_hourly_index(df):
    """Ensures every consecutive row is exactly 1 hour apart."""
    if not df.index.is_monotonic_increasing:
        raise ValueError("Timestamps are not sorted.")
    if df.index.has_duplicates:
        raise ValueError("Duplicate timestamps found.")
        
    gaps = df.index.to_series().diff().dropna()
    invalid = gaps != pd.Timedelta(hours=1)
    
    if invalid.any():
        print(f"  - Found {invalid.sum()} non-hourly gaps. Enforcing strict hourly continuity...")
        # Insert NaNs for missing hours
        df = df.asfreq("h")
        # Forward fill small gaps (up to 3 hours), drop the rest
        df = df.ffill(limit=3).dropna()
        
        # Re-check
        gaps = df.index.to_series().diff().dropna()
        if (gaps != pd.Timedelta(hours=1)).any():
            raise ValueError("Could not resolve all hourly gaps.")
            
    print("  - Hourly continuity verified (no missing hours).")
    return df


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

    print("\nCombining and resampling grid data...")
    grid = pd.concat(frames).sort_values("timestamp")
    grid = grid.set_index("timestamp")
    grid = grid[~grid.index.duplicated(keep="first")]
    
    # Clip negative solar noise at night
    grid["solar_mw"] = grid["solar_mw"].clip(lower=0.0)
    
    # Resample to hourly
    hourly = grid.resample("h", label="left", closed="left").mean()
    
    # CRITICAL 3: Force strict hourly index before weather merge
    hourly = hourly.asfreq("h")
    for c in ["solar_mw", "wind_mw", "demand_mw"]:
        hourly[c] = hourly[c].ffill(limit=3)
    hourly = hourly.dropna()
    
    print("Merging with NASA POWER Weather data...")
    weather = pd.read_parquet(PROCESSED_DIR / "nasa_power_weighted_ist.parquet")
    
    # IMPORTANT 6: Interval alignment
    # Ensure weather is in IST. (Fetch script outputs naive UTC).
    if weather.index.tz is None:
        weather.index = weather.index.tz_localize("UTC").tz_convert("Asia/Kolkata").tz_localize(None)
        # Shift by 30 mins to align NASA's :00 UTC intervals with IST hourly blocks
        weather.index = (weather.index + pd.Timedelta(minutes=30)).floor("h")
        
    # Inner join
    merged = hourly.join(weather, how="inner")
    
    # CRITICAL 3: Validate continuity post-merge
    merged = validate_hourly_index(merged)
    
    print("Calculating Net Load and NGI targets...")
    # FIXED Net Load: Demand - Solar - Wind
    merged["net_load_mw"] = merged["demand_mw"] - merged["solar_mw"] - merged["wind_mw"]
    
    # IMPORTANT 5: Shifted rolling window for Normalized Generation Index
    merged["solar_cap_proxy"] = (
        merged["solar_mw"]
        .rolling("30D", min_periods=168)
        .quantile(0.99)
        .shift(1)  # Shift by 1h so we only use historical capacity data
    )
    
    merged["solar_ngi"] = (
        merged["solar_mw"] / (merged["solar_cap_proxy"] + 1e-6)
    ).clip(0, 1.05)
    
    out_path = PROCESSED_DIR / "aligned_grid_weather.parquet"
    merged.to_parquet(out_path)
    
    print(f"\n✅ Aligned dataset saved to {out_path}")
    print(f"Shape: {merged.shape}")
    print(f"Date Range: {merged.index.min()} to {merged.index.max()}")


if __name__ == "__main__":
    align_and_clean()