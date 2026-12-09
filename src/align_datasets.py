"""Frequency-aware resampling, duplicate resolution, bounded weather upsampling."""
import pandas as pd
import numpy as np
from src.config import (
    RAW_DIR, PROCESSED_DIR,
    MIN_HOURLY_MINUTES_VALID, SOURCE_FREQ_HOURLY_THRESHOLD_MIN,
    MAX_WEATHER_GAP_HOURS,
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
    diffs = df.index.to_series().diff().dropna()
    if len(diffs) == 0:
        return 60.0
    return float(diffs.median().total_seconds() / 60.0)


def resolve_duplicate_timestamps(df, source_name):
    """
    - No duplicates: sorted as-is.
    - Identical / complementary NaN: combine first non-null per column.
    - Conflicting non-null: raise ValueError.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError(f"{source_name}: expected DatetimeIndex")
    if not df.index.has_duplicates:
        return df.sort_index()

    duplicate_rows = df[df.index.duplicated(keep=False)]
    unique_counts = duplicate_rows.groupby(level=0).nunique(dropna=True)
    conflict_matrix = unique_counts > 1
    conflicting_timestamps = conflict_matrix.any(axis=1)

    if conflicting_timestamps.any():
        examples = []
        for ts in conflict_matrix.index[conflicting_timestamps][:10]:
            cols = conflict_matrix.columns[conflict_matrix.loc[ts]].tolist()
            examples.append({"timestamp": str(ts), "columns": cols})
        raise ValueError(
            f"{source_name}: conflicting duplicate timestamps. "
            f"Examples: {examples}"
        )

    resolved = df.groupby(level=0, sort=True).first()
    resolved.index.name = df.index.name
    if resolved.index.has_duplicates:
        raise AssertionError(f"{source_name}: duplicate timestamps remain")
    return resolved


def resample_to_hourly(df, freq_minutes):
    """Frequency-aware aggregation with coverage check for sub-hourly data."""
    out = pd.DataFrame(index=pd.date_range(
        df.index.min().floor("h"), df.index.max().ceil("h"), freq="h"
    ))
    out.index.name = "timestamp"

    for col in ["solar_mw", "wind_mw", "demand_mw"]:
        if col not in df.columns:
            continue
        if freq_minutes >= SOURCE_FREQ_HOURLY_THRESHOLD_MIN:
            misaligned_mask = (
                (df.index.minute != 0)
                | (df.index.second != 0)
                | (df.index.microsecond != 0)
            )
            if misaligned_mask.any():
                bad = df.index[misaligned_mask][:5]
                raise ValueError(
                    f"Column '{col}': {misaligned_mask.sum()} timestamps "
                    f"not aligned to exact hour (hour-beginning assumed). "
                    f"Examples: {list(bad)}. Refusing to silently drop observations."
                )
            out[col] = df[col].reindex(out.index)
        else:
            one_min = df[col].resample("1min").last()
            limit = max(1, int(round(freq_minutes)))
            one_min = one_min.ffill(limit=limit)
            counts = one_min.notna().resample("h").sum()
            means  = one_min.resample("h").mean()
            means[counts < MIN_HOURLY_MINUTES_VALID] = np.nan
            out[col] = means

    return out.asfreq("h")


def upsample_weather_to_15min(weather_ist):
    """Upsample hourly weather to 15-min, bounded by MAX_WEATHER_GAP_HOURS."""
    if not isinstance(weather_ist.index, pd.DatetimeIndex):
        raise TypeError("Weather index must be a DatetimeIndex")
    if weather_ist.index.tz is None:
        raise ValueError("Weather timestamps must be timezone-aware")
    if not weather_ist.index.is_monotonic_increasing:
        raise ValueError("Weather timestamps must be sorted")
    if weather_ist.index.has_duplicates:
        raise ValueError("Weather timestamps contain duplicates")

    if not (
        (weather_ist.index.minute == 30).all()
        and (weather_ist.index.second == 0).all()
        and (weather_ist.index.microsecond == 0).all()
    ):
        raise ValueError(
            "Expected NASA hourly timestamps at :30 IST after UTC-to-IST conversion"
        )

    limit_15min = MAX_WEATHER_GAP_HOURS * 4
    return weather_ist.resample("15min").ffill(limit=limit_15min)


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
        df = resolve_duplicate_timestamps(df, source_name=p.name)

        freq = detect_source_frequency_minutes(df)
        h = resample_to_hourly(df, freq)
        hourly_frames.append(h)
        valid = h.notna().any(axis=1).sum()
        print(f"  [{ftype:8s}] {p.name}: freq≈{freq:.0f}min → {len(h)}h, {valid} valid")

    hourly = pd.concat(hourly_frames).sort_index()
    hourly = resolve_duplicate_timestamps(hourly, source_name="Cross-file Grid-India data")
    hourly = hourly.asfreq("h")
    if hourly.index.has_duplicates:
        raise AssertionError("Duplicate timestamps remain after resolution")

    for col in ["solar_mw", "wind_mw", "demand_mw"]:
        bad = (hourly[col] < -1.0) | (hourly[col] > 500000)
        if bad.any():
            print(f"  ⚠ {col}: {bad.sum()} out-of-range → NaN")
            hourly.loc[bad, col] = np.nan
    hourly["solar_mw"] = hourly["solar_mw"].clip(lower=0.0)

    print("Merging weather...")
    weather = pd.read_parquet(PROCESSED_DIR / "nasa_power_weighted_utc.parquet")
    weather_ist = weather.tz_localize("UTC").tz_convert("Asia/Kolkata")
    weather_15 = upsample_weather_to_15min(weather_ist)
    weather_hourly = weather_15.resample("h").mean()
    weather_hourly.index = weather_hourly.index.tz_localize(None)

    merged = hourly.join(weather_hourly, how="inner").asfreq("h")
    merged["net_load_mw"] = merged["demand_mw"] - merged["solar_mw"] - merged["wind_mw"]

    # ------------------------------------------------------------------
    # solar_cap_proxy: 30-day trailing 99th-percentile capacity proxy.
    #
    # To prevent scattered NaN in solar_mw from nulling out the entire
    # rolling window (which cascades to solar_ngi → lags → dropna → empty
    # training split), we:
    #   1. Fill small causal gaps (≤3h) in the series used for the proxy.
    #      The TARGET (solar_mw.shift(-h)) still uses UNFILLED solar_mw.
    #   2. Relax min_periods from 720 (30 days) to 360 (15 days), so a
    #      window is only invalid if <50% of hours are observed. A p99
    #      estimated from 15 days of hourly data is statistically stable.
    #   3. Shift by 1h so the proxy only uses information available at
    #      the forecast origin (leak prevention).
    # ------------------------------------------------------------------
    solar_mw_for_cap = merged["solar_mw"].ffill(limit=3)
    merged["solar_cap_proxy"] = (
        solar_mw_for_cap
        .rolling("30D", min_periods=int(720 * 0.5))
        .quantile(0.99)
        .shift(1)
    )

    merged["solar_ngi"] = (
        merged["solar_mw"] / (merged["solar_cap_proxy"] + 1e-6)
    ).clip(0, 1.05)

    out = PROCESSED_DIR / "aligned_grid_weather.parquet"
    merged.to_parquet(out)
    complete = merged[["solar_mw", "wind_mw", "demand_mw"]].notna().all(axis=1).sum()
    cap_valid = merged["solar_cap_proxy"].notna().sum()
    ngi_valid = merged["solar_ngi"].notna().sum()
    print(f"\n✅ {out} | shape={merged.shape}")
    print(f"   complete-target: {complete}/{len(merged)}")
    print(f"   cap_proxy valid: {cap_valid}/{len(merged)}")
    print(f"   solar_ngi valid: {ngi_valid}/{len(merged)}")


if __name__ == "__main__":
    align_and_clean()