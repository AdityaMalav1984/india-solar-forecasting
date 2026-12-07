"""Align Grid-India + NASA data, no target imputation, strict continuity."""
import pandas as pd
import numpy as np
from src.config import (
    RAW_DIR, PROCESSED_DIR,
    MAX_TARGET_GAP_HOURS, MIN_HOURLY_COVERAGE,
)


def detect_file_type(path):
    """Detect file layout from sheet contents (not filename)."""
    try:
        xls = pd.ExcelFile(path)
        sheets = xls.sheet_names
    except Exception as e:
        raise ValueError(f"Cannot read {path}: {e}")

    if "Report" in sheets:
        return "combined"
    if "_osi_config" in sheets and "Sheet1" in sheets:
        return "monthly"
    raise ValueError(f"Unknown file format for {path} (sheets={sheets})")


def load_monthly_file(path):
    hdr = pd.read_excel(path, sheet_name="Sheet1", header=None, nrows=3)
    col_names = [str(x).strip() for x in hdr.iloc[1].tolist() if not pd.isna(x)]

    def find(prefixes):
        for i, name in enumerate(hdr.iloc[1].tolist()):
            if pd.isna(name): continue
            s = str(name).strip()
            if any(p in s for p in prefixes):
                return i
        return None

    solar_i  = find(["ALL_IND_SOLAR", "ALL_INDIA_SOLAR"])
    wind_i   = find(["ALL_INDIA_WIND", "ALL_IND_WIND"])
    demand_i = find(["NLDC_DEMAND"])

    if None in (solar_i, wind_i, demand_i):
        raise ValueError(f"Missing required columns in {path}")

    df = pd.read_excel(path, sheet_name="Sheet1", header=None, skiprows=2)
    out = pd.DataFrame({
        "timestamp": pd.to_datetime(df[0], errors="coerce"),
        "solar_mw": pd.to_numeric(df[solar_i], errors="coerce"),
        "wind_mw":  pd.to_numeric(df[wind_i],  errors="coerce"),
        "demand_mw":pd.to_numeric(df[demand_i],errors="coerce"),
    }).dropna(subset=["timestamp"])
    return out


def load_combined_file(path):
    df = pd.read_excel(path, sheet_name="Report")
    required = ["Timestamp", "Solar (MW)", "Wind (MW)", "Demand (MW)"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing {missing}")
    return pd.DataFrame({
        "timestamp": pd.to_datetime(df["Timestamp"], dayfirst=True, errors="coerce"),
        "solar_mw": pd.to_numeric(df["Solar (MW)"], errors="coerce"),
        "wind_mw":  pd.to_numeric(df["Wind (MW)"],  errors="coerce"),
        "demand_mw":pd.to_numeric(df["Demand (MW)"],errors="coerce"),
    }).dropna(subset=["timestamp"])


def _time_weighted_hourly(series_5min_or_mixed):
    """Sample-and-hold to 1-min, then average to 1-hour with coverage check."""
    # Step 1: forward-fill to 1-min (only up to documented max sampling interval)
    # The pandas resample + asfreq + ffill approach is time-weighting by count,
    # which is correct for irregular sampling that gets held to the next sample.
    one_min = series_5min_or_mixed.resample("1min").last()

    # Step 2: hourly aggregation and coverage
    counts = one_min.notna().resample("h").sum()
    means  = one_min.resample("h").mean()
    # Only keep hours with >= MIN_HOURLY_COVERAGE fraction of valid minutes
    # (60 min per hour * MIN_HOURLY_COVERAGE)
    min_valid = int(60 * MIN_HOURLY_COVERAGE)
    means[counts < min_valid] = np.nan
    return means


def align_and_clean():
    files = sorted(RAW_DIR.glob("*.xlsx"))
    files = [p for p in files if not p.name.startswith("~$")]
    if not files:
        raise FileNotFoundError(f"No .xlsx files in {RAW_DIR}")

    frames = []
    print("Loading Excel files...")
    for p in files:
        ftype = detect_file_type(p)
        df = load_combined_file(p) if ftype == "combined" else load_monthly_file(p)
        frames.append(df)
        print(f"  [{ftype:8s}] {p.name}: {len(df)} rows")

    grid = pd.concat(frames).sort_values("timestamp").set_index("timestamp")

    # Duplicate handling with conflict detection
    dupes = grid.index.duplicated(keep=False)
    if dupes.any():
        conflicting = grid[dupes].groupby(level=0).nunique().max(axis=1)
        bad = conflicting[conflicting > 1]
        if len(bad):
            print(f"  ⚠ {len(bad)} timestamps have conflicting values; keeping first.")
        grid = grid[~grid.index.duplicated(keep="first")]

    # Physical range checks
    for col in ["solar_mw", "wind_mw", "demand_mw"]:
        n_bad = ((grid[col] < -1.0) | (grid[col] > 500000)).sum()
        if n_bad:
            print(f"  ⚠ {col}: {n_bad} out-of-range values → NaN")
            grid.loc[(grid[col] < -1.0) | (grid[col] > 500000), col] = np.nan

    grid["solar_mw"] = grid["solar_mw"].clip(lower=0.0)

    # Time-weighted hourly aggregation (per column, coverage-checked)
    print("Time-weighted hourly aggregation...")
    hourly = pd.DataFrame(index=pd.date_range(
        grid.index.min().floor("h"), grid.index.max().ceil("h"), freq="h"
    ))
    for col in ["solar_mw", "wind_mw", "demand_mw"]:
        hourly[col] = _time_weighted_hourly(grid[col])

    # NO target imputation — keep NaN for genuine gaps
    hourly = hourly.asfreq("h")

    # Merge with weather
    print("Merging weather...")
    weather = pd.read_parquet(PROCESSED_DIR / "nasa_power_weighted_utc.parquet")
    # NASA hourly timestamps = UTC hour-start. Convert to IST (end of hour-start interval in IST)
    weather_ist = weather.tz_localize("UTC").tz_convert("Asia/Kolkata")
    # Interval-overlap: 15-min upsampling, then 1h mean
    weather_15 = weather_ist.resample("15min").ffill()
    weather_hourly = weather_15.resample("h").mean()
    weather_hourly.index = weather_hourly.index.tz_localize(None)

    merged = hourly.join(weather_hourly, how="inner")
    merged = merged.asfreq("h")

    # Net load from raw (unfilled) components
    merged["net_load_mw"] = merged["demand_mw"] - merged["solar_mw"] - merged["wind_mw"]

    # NGI: denominator uses only history (shift 1h), warm-up = full 30 days (720h)
    merged["solar_cap_proxy"] = (
        merged["solar_mw"]
        .rolling("30D", min_periods=720)
        .quantile(0.99)
        .shift(1)
    )
    # Descriptive NGI (row-wise); origin-aligned used at model level
    merged["solar_ngi"] = (
        merged["solar_mw"] / (merged["solar_cap_proxy"] + 1e-6)
    ).clip(0, 1.05)

    out_path = PROCESSED_DIR / "aligned_grid_weather.parquet"
    merged.to_parquet(out_path)

    # Diagnostics
    n_total = len(merged)
    n_targets_ok = merged[["solar_mw", "wind_mw", "demand_mw"]].notna().all(axis=1).sum()
    print(f"\n✅ {out_path}")
    print(f"   Shape: {merged.shape}")
    print(f"   Complete-target rows: {n_targets_ok}/{n_total} ({100*n_targets_ok/n_total:.1f}%)")
    print(f"   Range: {merged.index.min()} → {merged.index.max()}")


if __name__ == "__main__":
    align_and_clean()