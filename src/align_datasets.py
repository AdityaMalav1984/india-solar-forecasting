"""Frequency-aware resampling with bounded sample-and-hold."""
import pandas as pd
import numpy as np
from src.config import (
    RAW_DIR, PROCESSED_DIR,
    MIN_HOURLY_MINUTES_VALID, SOURCE_FREQ_HOURLY_THRESHOLD_MIN,
)


def detect_file_type(path):
    xls = pd.ExcelFile(path)
    sheets = xls.sheet_names
    if "Report" in sheets:
        return "combined"
    if "_osi_config" in sheets and "Sheet1" in sheets:
        return "monthly"
    raise ValueError(f"Unknown layout in {path}: {sheets}")


def load_monthly_file(path):
    hdr = pd.read_excel(path, sheet_name="Sheet1", header=None, nrows=3)

    def find(prefixes):
        for i, name in enumerate(hdr.iloc[1].tolist()):
            if pd.isna(name):
                continue
            s = str(name).strip()
            if any(p in s for p in prefixes):
                return i
        return None

    s_i = find(["ALL_IND_SOLAR", "ALL_INDIA_SOLAR"])
    w_i = find(["ALL_INDIA_WIND", "ALL_IND_WIND"])
    d_i = find(["NLDC_DEMAND"])
    if None in (s_i, w_i, d_i):
        raise ValueError(f"Missing columns in {path}")

    df = pd.read_excel(path, sheet_name="Sheet1", header=None, skiprows=2)
    return pd.DataFrame({
        "timestamp": pd.to_datetime(df[0], errors="coerce"),
        "solar_mw": pd.to_numeric(df[s_i], errors="coerce"),
        "wind_mw":  pd.to_numeric(df[w_i], errors="coerce"),
        "demand_mw":pd.to_numeric(df[d_i], errors="coerce"),
    }).dropna(subset=["timestamp"])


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


def detect_source_frequency_minutes(df):
    """Median gap between source timestamps, in minutes."""
    diffs = df.index.to_series().diff().dropna()
    if len(diffs) == 0:
        return 60.0
    return float(diffs.median().total_seconds() / 60.0)


def resample_to_hourly(df, freq_minutes):
    """
    Frequency-aware aggregation:
      - Already hourly (>=45min): use directly.
      - Sub-hourly: resample to 1-min, bounded ffill by source frequency, hourly mean.
      - Require >= MIN_HOURLY_MINUTES_VALID valid 1-min bins per hour.
    """
    out = pd.DataFrame(index=pd.date_range(
        df.index.min().floor("h"), df.index.max().ceil("h"), freq="h"
    ))
    out.index.name = "timestamp"

    for col in ["solar_mw", "wind_mw", "demand_mw"]:
        if freq_minutes >= SOURCE_FREQ_HOURLY_THRESHOLD_MIN:
            # Already hourly — use values as-is (assume hour-beginning labels)
            series = df[col].copy()
            series = series.reindex(out.index, method=None)
            # If timestamps don't align exactly to hours, snap
            if series.isna().all():
                series = df[col].resample("h").mean()
            out[col] = series
        else:
            # Sub-hourly: 1-min last value, bounded ffill
            one_min = df[col].resample("1min").last()
            limit = max(1, int(round(freq_minutes)))
            one_min = one_min.ffill(limit=limit)
            counts = one_min.notna().resample("h").sum()
            means  = one_min.resample("h").mean()
            means[counts < MIN_HOURLY_MINUTES_VALID] = np.nan
            out[col] = means

    return out.asfreq("h")


def align_and_clean():
    files = sorted([p for p in RAW_DIR.glob("*.xlsx") if not p.name.startswith("~$")])
    if not files:
        raise FileNotFoundError(f"No .xlsx files in {RAW_DIR}")

    hourly_frames = []
    print("Processing Excel files (frequency-aware)...")
    for p in files:
        ftype = detect_file_type(p)
        df = load_combined_file(p) if ftype == "combined" else load_monthly_file(p)
        df = df.sort_values("timestamp").set_index("timestamp")

        # Duplicate handling with conflict diagnostics
        dupes = df.index.duplicated(keep=False)
        if dupes.any():
            conflicting = df[dupes].groupby(level=0).nunique().max(axis=1)
            n_conflict = (conflicting > 1).sum()
            print(f"  ⚠ {p.name}: {n_conflict}/{dupes.sum()//2} duplicated timestamps with conflicts")
            df = df[~df.index.duplicated(keep="first")]

        freq = detect_source_frequency_minutes(df)
        h = resample_to_hourly(df, freq)
        hourly_frames.append(h)
        valid = h.notna().any(axis=1).sum()
        print(f"  [{ftype:8s}] {p.name}: freq≈{freq:.0f}min → "
              f"{len(h)}h, {valid} valid")

    hourly = pd.concat(hourly_frames).sort_index()

    # Cross-file conflict check BEFORE deduplication
    dupes = hourly.index.duplicated(keep=False)
    if dupes.any():
        conflict = hourly[dupes].groupby(level=0).nunique()
        n_conflict = (conflict > 1).any(axis=1).sum()
        if n_conflict > 0:
            examples = list(conflict[(conflict > 1).any(axis=1)].index[:5])
            print(f"  ⚠ {n_conflict} timestamps across files have conflicting values")
            print(f"    First 5: {examples}")
        hourly = hourly[~hourly.index.duplicated(keep="first")]
    hourly = hourly.asfreq("h")

    # Physical range checks
    for col in ["solar_mw", "wind_mw", "demand_mw"]:
        bad = (hourly[col] < -1.0) | (hourly[col] > 500000)
        if bad.any():
            print(f"  ⚠ {col}: {bad.sum()} out-of-range → NaN")
            hourly.loc[bad, col] = np.nan
    hourly["solar_mw"] = hourly["solar_mw"].clip(lower=0.0)

    # NO target imputation. NO ffill(limit=3) on targets. Missing = NaN.

    # Merge weather (interval-aware via 15-min upsample)
    print("Merging weather...")
    weather = pd.read_parquet(PROCESSED_DIR / "nasa_power_weighted_utc.parquet")
    weather_ist = weather.tz_localize("UTC").tz_convert("Asia/Kolkata")
    weather_15 = weather_ist.resample("15min").ffill(limit=4)
    weather_hourly = weather_15.resample("h").mean()
    weather_hourly.index = weather_hourly.index.tz_localize(None)

    merged = hourly.join(weather_hourly, how="inner").asfreq("h")

    merged["net_load_mw"] = merged["demand_mw"] - merged["solar_mw"] - merged["wind_mw"]

    merged["solar_cap_proxy"] = (
        merged["solar_mw"].rolling("30D", min_periods=720).quantile(0.99).shift(1)
    )
    merged["solar_ngi"] = (
        merged["solar_mw"] / (merged["solar_cap_proxy"] + 1e-6)
    ).clip(0, 1.05)

    out = PROCESSED_DIR / "aligned_grid_weather.parquet"
    merged.to_parquet(out)

    complete = merged[["solar_mw", "wind_mw", "demand_mw"]].notna().all(axis=1).sum()
    print(f"\n✅ {out}")
    print(f"   Shape: {merged.shape}")
    print(f"   Complete-target: {complete}/{len(merged)}")
    print(f"   Range: {merged.index.min()} → {merged.index.max()}")


if __name__ == "__main__":
    align_and_clean()