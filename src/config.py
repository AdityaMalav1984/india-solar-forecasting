from pathlib import Path

# --- Paths ---
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

# Ensure directories exist
for d in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# --- Date Range (matches your uploaded files) ---
START_DATE = "20210901"
END_DATE   = "20250630"

# --- Strict Chronological Splits (Zero Data Leakage) ---
# Train: Sept 2021 - Dec 2023 (~28 months)
# Val:   Jan 2024 - Dec 2024 (12 months)
# Test:  Jan 2025 - Jun 2025 (6 months)
TRAIN_END = "2023-12-31 23:00:00"
VAL_END   = "2024-12-31 23:00:00"

# --- Solar Hubs for NASA POWER ---
SOLAR_HUBS = {
    "bhadla_rj":   {"lat": 27.53, "lon": 71.91, "weight": 0.30},  # Northern / Arid
    "khavda_gj":   {"lat": 23.90, "lon": 71.19, "weight": 0.25},  # Western
    "pavagada_ka": {"lat": 14.27, "lon": 77.44, "weight": 0.20},  # Southern
    "rewa_mp":     {"lat": 24.48, "lon": 81.55, "weight": 0.12},  # Central
    "kurnool_ap":  {"lat": 15.68, "lon": 78.28, "weight": 0.13},  # Peninsular
}

# --- NASA POWER Parameters ---
NASA_PARAMS = [
    "ALLSKY_SFC_SW_DWN",  # All-sky irradiance
    "CLRSKY_SFC_SW_DWN",  # Clear-sky irradiance
    "ALLSKY_KT",          # Clearness index
    "SZA",                # Solar Zenith Angle
    "T2M",                # Temp at 2m
    "RH2M",               # Relative Humidity
    "WS10M",              # Wind Speed at 10m
    "PRECTOTCORR",        # Precipitation
]

# --- Global Random Seed ---
RANDOM_SEED = 42