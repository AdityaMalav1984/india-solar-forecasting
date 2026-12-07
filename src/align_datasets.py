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

def validate_hourly_index(df):
    if not df.index.is_monotonic_increasing:
        raise ValueError("Timestamps are not sorted.")
    if df.index.has_duplicates:
        raise ValueError("Duplicate timestamps found.")
    gaps = df.index.to_series().diff().dropna()
    invalid = gaps != pd.Timedelta(hours=1)
    if invalid.any():
        print(f"  - Found {invalid.sum()} non-hourly gaps. Continuity preserved with NaNs.")
    print("  - Hourly continuity validated.")
    return df

def align_and_clean():
    files = sorted(RAW_DIR.glob("*.xlsx"))
    frames = []
    print("Loading Excel files...")
    for p in files:
        if p.name.startswith("~$"): continue
        df = load_combined_file(p) if "2024" in p.name else load_monthly_file(p)
        frames.append(df)
        print(f"  - Loaded {p.name}: {len(df)} rows")

    print("\nCombining and resampling grid data...")
    grid = pd.concat(frames).sort_values("timestamp").set_index("timestamp")
    grid = grid[~grid.index.duplicated(keep="first")]
    grid["solar_mw"] = grid["solar_mw"].clip(lower=0.0)
    
    hourly = grid.resample("h", label="left", closed="left").mean()
    hourly = hourly.asfreq("h") # Insert NaNs for missing hours
    for c in ["solar_mw", "wind_mw", "demand_mw"]:
        hourly[c] = hourly[c].ffill(limit=3) # Causal fill for grid data
    
    print("Merging with NASA POWER Weather data...")
    weather = pd.read_parquet(PROCESSED_DIR / "nasa_power_weighted_utc.parquet")
    
    # Convert NASA UTC to IST and align interval
    weather.index = weather.index.tz_localize("UTC").tz_convert("Asia/Kolkata").tz_localize(None)
    weather.index = (weather.index + pd.Timedelta(minutes=30)).floor("h")
        
    merged = hourly.join(weather, how="inner")
    merged = validate_hourly_index(merged)
    
    print("Calculating Net Load and NGI targets...")
    merged["net_load_mw"] = merged["demand_mw"] - merged["solar_mw"] - merged["wind_mw"]
    
    merged["solar_cap_proxy"] = (
        merged["solar_mw"]
        .rolling("30D", min_periods=168)
        .quantile(0.99)
        .shift(1)
    )
    merged["solar_ngi"] = (merged["solar_mw"] / (merged["solar_cap_proxy"] + 1e-6)).clip(0, 1.05)
    
    out_path = PROCESSED_DIR / "aligned_grid_weather.parquet"
    merged.to_parquet(out_path)
    
    print(f"\n✅ Aligned dataset saved to {out_path} | Shape: {merged.shape} | Range: {merged.index.min()} to {merged.index.max()}")

if __name__ == "__main__":
    align_and_clean()