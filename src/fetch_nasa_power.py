import json
import time
import requests
import pandas as pd
import numpy as np
from tqdm import tqdm
from src.config import (
    SOLAR_HUBS, NASA_PARAMS, START_DATE, END_DATE, RAW_DIR, PROCESSED_DIR
)

API_URL = "https://power.larc.nasa.gov/api/temporal/hourly/point"


def _chunk_by_year(start: str, end: str):
    """Splits the date range into 1-year chunks to prevent API timeouts."""
    for y in range(int(start[:4]), int(end[:4]) + 1):
        cs = max(start, f"{y}0101")
        ce = min(end,   f"{y}1231")
        if cs <= ce:
            yield cs, ce


def _fetch_one(start, end, lat, lon, cache_path):
    """Fetches API data, utilizing local cache if available."""
    if cache_path.exists():
        return json.loads(cache_path.read_text())

    params = {
        "parameters": ",".join(NASA_PARAMS),
        "community": "RE",
        "longitude": lon, "latitude": lat,
        "start": start, "end": end,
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
            print(f"\n  Retry {attempt+1}/5 in {wait}s ({e})")
            time.sleep(wait)
            
    raise RuntimeError(f"NASA POWER failed for {lat},{lon} {start}-{end}")


def fetch_hub_weather(name: str, lat: float, lon: float) -> pd.DataFrame:
    frames = []
    for cs, ce in tqdm(list(_chunk_by_year(START_DATE, END_DATE)), desc=name, leave=False):
        cache = RAW_DIR / f"nasa_{name}_{cs}_{ce}.json"
        payload = _fetch_one(cs, ce, lat, lon, cache)
        
        data = payload["properties"]["parameter"]
        df = pd.DataFrame(data)
        
        # Convert UTC -> IST, hour-beginning IST (floor)
        df.index = pd.to_datetime(df.index, format="%Y%m%d%H", utc=True)
        # Keep in UTC. We will align intervals explicitly in align_datasets.py
        df.index = df.index.tz_localize(None)
        df.index.name = "timestamp"
        frames.append(df)

    out = pd.concat(frames).sort_index()
    # Replace NASA's missing value sentinel (-999) with NaN
    out = out.replace(-999.0, np.nan).interpolate(method="time", limit=3)
    out = out[~out.index.duplicated(keep="first")]
    return out


def build_weighted_weather():
    hub_dfs = {}
    print(f"Fetching NASA POWER data ({START_DATE} to {END_DATE})...")
    
    for name, info in SOLAR_HUBS.items():
        df = fetch_hub_weather(name, info["lat"], info["lon"])
        hub_dfs[name] = df
        df.to_parquet(PROCESSED_DIR / f"weather_{name}.parquet")
        time.sleep(1.0)  # Polite API rate limit

    # Compute capacity-weighted spatial average
    idx = hub_dfs[next(iter(hub_dfs))].index
    weighted = pd.DataFrame(0.0, index=idx, columns=NASA_PARAMS)
    
    for name, info in SOLAR_HUBS.items():
        weighted += hub_dfs[name].reindex(idx) * info["weight"]

    # Keep individual hub irradiance for downstream SHAP / VSN interpretability
    for name, df in hub_dfs.items():
        weighted[f"ghi_{name}"] = df["ALLSKY_SFC_SW_DWN"].reindex(idx)

    out = PROCESSED_DIR / "nasa_power_weighted_ist.parquet"
    weighted.to_parquet(out)
    print(f"\nSaved weighted weather dataset to {out}")
    print(f"Shape: {weighted.shape} | Range: {weighted.index.min()} to {weighted.index.max()}")


if __name__ == "__main__":
    build_weighted_weather()