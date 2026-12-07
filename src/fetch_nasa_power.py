"""Fetch NASA POWER hourly data with strict validation."""
import json
import time
import requests
import pandas as pd
import numpy as np
from tqdm import tqdm
from src.config import (
    SOLAR_HUBS, NASA_PARAMS, NASA_RADIATION_COLS,
    START_DATE, END_DATE, RAW_DIR, PROCESSED_DIR, MAX_WEATHER_GAP_HOURS
)

API_URL = "https://power.larc.nasa.gov/api/temporal/hourly/point"


def _chunk_by_year(start: str, end: str):
    for y in range(int(start[:4]), int(end[:4]) + 1):
        cs = max(start, f"{y}0101")
        ce = min(end,   f"{y}1231")
        if cs <= ce:
            yield cs, ce


def _fetch_one(start, end, lat, lon, cache_path):
    if cache_path.exists():
        return json.loads(cache_path.read_text())
    params = {
        "parameters": ",".join(NASA_PARAMS), "community": "RE",
        "longitude": lon, "latitude": lat, "start": start, "end": end,
        "format": "JSON", "time-standard": "UTC",
    }
    for attempt in range(5):
        try:
            r = requests.get(API_URL, params=params, timeout=180)
            r.raise_for_status()
            payload = r.json()
            cache_path.write_text(json.dumps(payload))
            return payload
        except Exception as e:
            wait = 2 ** attempt
            print(f"    retry {attempt+1}/5 in {wait}s: {e}")
            time.sleep(wait)
    raise RuntimeError(f"NASA POWER failed for {lat},{lon} {start}-{end}")


def fetch_hub_weather(name, lat, lon):
    frames = []
    for cs, ce in tqdm(list(_chunk_by_year(START_DATE, END_DATE)), desc=name, leave=False):
        cache = RAW_DIR / f"nasa_{name}_{cs}_{ce}.json"
        payload = _fetch_one(cs, ce, lat, lon, cache)
        data = payload["properties"]["parameter"]
        missing_params = [p for p in NASA_PARAMS if p not in data]
        if missing_params:
            raise ValueError(f"{name}: NASA POWER missing params {missing_params}")

        df = pd.DataFrame(data)
        df.index = pd.to_datetime(df.index, format="%Y%m%d%H", utc=True)
        df.index = df.index.tz_localize(None)
        df.index.name = "timestamp"
        frames.append(df)

    out = pd.concat(frames).sort_index()
    assert not out.index.has_duplicates, f"{name}: duplicate NASA timestamps"
    out = out.replace(-999.0, np.nan)

    # Impute non-radiation only (causal ffill, bounded)
    non_rad = [c for c in out.columns if c not in NASA_RADIATION_COLS]
    out[non_rad] = out[non_rad].ffill(limit=MAX_WEATHER_GAP_HOURS)

    # Radiation: leave NaN; nightime=0 handled in engineer_features
    return out


def build_weighted_weather():
    hub_dfs = {}
    print(f"Fetching NASA POWER ({START_DATE} → {END_DATE})...")
    for name, info in SOLAR_HUBS.items():
        df = fetch_hub_weather(name, info["lat"], info["lon"])
        hub_dfs[name] = df
        df.to_parquet(PROCESSED_DIR / f"weather_{name}.parquet")
        time.sleep(1.0)

    idx = hub_dfs[next(iter(hub_dfs))].index
    weighted_sum = pd.DataFrame(0.0, index=idx, columns=NASA_PARAMS)
    weight_sum   = pd.DataFrame(0.0, index=idx, columns=NASA_PARAMS)

    for name, info in SOLAR_HUBS.items():
        hub = hub_dfs[name].reindex(idx)
        valid = hub.notna()
        weighted_sum += hub.fillna(0.0) * info["weight"]
        weight_sum   += valid * info["weight"]

    weighted = weighted_sum / weight_sum.replace(0.0, np.nan)

    for name, df in hub_dfs.items():
        weighted[f"ghi_{name}"] = df["ALLSKY_SFC_SW_DWN"].reindex(idx)

    # Coverage tracking (non-NaN weight fraction per row)
    weighted["hub_coverage"] = (weight_sum / sum(i["weight"] for i in SOLAR_HUBS.values())).mean(axis=1)

    out = PROCESSED_DIR / "nasa_power_weighted_utc.parquet"
    weighted.to_parquet(out)
    print(f"Saved {out} | shape={weighted.shape}")
    print(f"  Coverage: min={weighted['hub_coverage'].min():.2f}, "
          f"mean={weighted['hub_coverage'].mean():.2f}")


if __name__ == "__main__":
    build_weighted_weather()