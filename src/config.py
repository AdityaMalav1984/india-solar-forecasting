from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

for d in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

START_DATE = "20210901"
END_DATE   = "20250630"

TRAIN_END = "2023-12-31 23:00:00"
VAL_END   = "2024-12-31 23:00:00"

SOLAR_HUBS = {
    "bhadla_rj":   {"lat": 27.53, "lon": 71.91, "weight": 0.30},
    "khavda_gj":   {"lat": 23.90, "lon": 71.19, "weight": 0.25},
    "pavagada_ka": {"lat": 14.27, "lon": 77.44, "weight": 0.20},
    "rewa_mp":     {"lat": 24.48, "lon": 81.55, "weight": 0.12},
    "kurnool_ap":  {"lat": 15.68, "lon": 78.28, "weight": 0.13},
}

NASA_PARAMS = [
    "ALLSKY_SFC_SW_DWN", "CLRSKY_SFC_SW_DWN", "ALLSKY_KT",
    "T2M", "RH2M", "WS10M", "PRECTOTCORR",
]
NASA_RADIATION_COLS = ["ALLSKY_SFC_SW_DWN", "CLRSKY_SFC_SW_DWN", "ALLSKY_KT"]

# Imputation policy
MAX_WEATHER_GAP_HOURS = 3
MIN_HOURLY_COVERAGE = 0.80
MIN_HOURLY_MINUTES_VALID = 48

# Source-frequency-aware resampling thresholds (minutes)
SOURCE_FREQ_HOURLY_THRESHOLD_MIN = 45  # >=45min → treat as already hourly

RANDOM_SEED = 42
PYTHON_MIN_VERSION = (3, 10)