# Multi-Horizon Solar & Net-Load Forecasting for the Indian Power Grid

This repository contains the complete, reproducible pipeline for **Multi-Horizon (1h, 6h, 24h) Solar Generation and Net-Load forecasting** on the Indian power grid. 

The framework fuses **Grid-India (POSOCO)** generation data with **NASA POWER** satellite weather data across 5 major utility-scale solar hubs (Bhadla, Khavda, Pavagada, Rewa, Kurnool). It mitigates non-stationarity via a rolling-peak Capacity Utilization Factor (CUF) proxy and uses physics-informed features (Cloud Attenuation Ratio, PV Cell Temperature). 

---

## 📊 Datasets Used

### 1. Grid-India (POSOCO) Power System Data
* **Source:** Mendeley Data (`DOI: 10.17632/y58jknpgs8.2`)
* **Time Span:** September 2021 – June 2025
* **Resolution:** The raw data contains a mix of **5-minute** (2021-2022) and **10-second** (2023) SCADA resolution. The pipeline mathematically resamples all data to strict **hourly** intervals to match the weather data.
* **Variables Extracted:**
  * `NLDC_DEMAND|P` (Total India Demand in MW)
  * `ALL_IND_SOLAR|P` (Total India Solar Generation in MW)
  * `ALL_INDIA_WIND|P` (Total India Wind Generation in MW)
* **Derived Targets:** 
  * **`net_load_mw`**: `Demand - Solar` (representing the residual load the grid must manage).
  * **`solar_cuf`**: Solar Generation normalized by a 30-day trailing 99th-percentile capacity proxy. This solves the non-stationarity problem of India's rapidly expanding solar capacity (2021–2025).

### 2. NASA POWER Hourly Satellite Weather Data
* **Source:** NASA POWER Hourly Point API (`community=RE`)
* **Time Span:** September 2021 – June 2025
* **Spatial Fusion:** Because Grid-India aggregates generation at the national level, weather is pulled from **5 major utility-scale solar hubs** and combined using a capacity-weighted spatial average:
  * **Bhadla Solar Park, Rajasthan** (30% weight)
  * **Khavda Solar Park, Gujarat** (25% weight)
  * **Pavagada Solar Park, Karnataka** (20% weight)
  * **Rewa Ultra Mega Solar, MP** (12% weight)
  * **Kurnool Solar Park, AP** (13% weight)
* **Variables Extracted:**
  * `ALLSKY_SFC_SW_DWN` (All-sky surface shortwave irradiance)
  * `CLRSKY_SFC_SW_DWN` (Clear-sky irradiance)
  * `ALLSKY_KT` (Clearness index)
  * `SZA` (Solar Zenith Angle)
  * `T2M` (Temperature at 2m), `RH2M` (Relative Humidity), `WS10M` (Wind Speed), `PRECTOTCORR` (Precipitation)
* **Alignment:** NASA data is fetched in UTC and shifted by `+05:30` to synchronize perfectly with Grid-India's IST timestamps. Missing nighttime irradiance `-999` values are correctly filled as `0.0`.

---

## Key Results & Scientific Contributions

1. **The "Horizon Paradox"**: Our ablation study reveals that adding exogenous weather features actually *degrades* short-horizon (1h) forecasts due to feature noise, but significantly *improves* long-horizon (24h) forecasts.
2. **Probabilistic Forecasting**: We implement a Temporal Fusion Transformer (TFT) that outputs P10/P50/P90 quantiles. The TFT reduces **Ramp-Rate Error (RRE) by ~16%** compared to LightGBM, which is critical for grid stability during morning/evening ramps.
3. **Spatial Interpretability**: The TFT's Variable Selection Network (VSN) proves that irradiance at the **Bhadla Solar Park (Rajasthan)** dominates 60% of the decoder feature importance for national-level forecasting.

### Table I: Multi-Horizon Benchmark (Solar CUF)

| Horizon | Model | RMSE | nRMSE (%) | RRE (Ramp Error) | PICP 80% |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1-Hour** | LightGBM | 0.0885 | 8.85 | 0.0153 | -- |
| | **TFT (Proposed)** | 0.0910 | 9.10 | **0.0123** | 69.1% |
| **6-Hour** | LightGBM | 0.0921 | 9.21 | 0.0139 | -- |
| | **TFT (Proposed)** | **0.0912** | **9.12** | **0.0121** | 65.5% |
| **24-Hour** | LightGBM | 0.0909 | 9.09 | 0.0145 | -- |
| | **TFT (Proposed)** | **0.0908** | **9.08** | **0.0122** | 67.7% |

### Table II: Ablation Study (LightGBM)
*Demonstrating the "Horizon Paradox" where weather hurts at 1h but helps at 24h.*

| Horizon | Configuration | nRMSE (%) | ΔnRMSE (%) |
| :--- | :--- | :--- | :--- |
| **1h** | A: Lag + Calendar Only | 7.67 | -- |
| | B: + NASA POWER Weather | 7.91 | +0.24 |
| | C: + Physics & Ramps | 8.79 | +1.12 |
| **24h** | A: Lag + Calendar Only | 10.32 | -- |
| | B: + NASA POWER Weather | 9.49 | -0.83 |
| | C: + Physics & Ramps | **9.09** | **-1.23** |

---

## Interpretability & Feature Importance

### 1. SHAP Values (LightGBM)
The SHAP plots below show exactly *why* the tree model makes its predictions. 
*Notice how `hour_cos` (time of day) and `ghi_bhadla_rj` (Rajasthan irradiance) dominate short-term solar forecasting, while `net_load_lag_1` dominates net-load.*

**Solar CUF (1-Hour Ahead)**
![SHAP Solar 1h](./results/shap_solar_cuf_h1.png)

**Solar CUF (24-Hour Ahead)**
![SHAP Solar 24h](./results/shap_solar_cuf_h24.png)

**Net-Load (1-Hour Ahead)**
![SHAP NetLoad 1h](./results/shap_net_load_mw_h1.png)

**Net-Load (24-Hour Ahead)**
![SHAP NetLoad 24h](./results/shap_net_load_mw_h24.png)

### 2. Temporal Fusion Transformer (TFT) Interpretability
The TFT natively separates *known future inputs* (weather, time) from *past-only inputs* (historical generation). It uses a Variable Selection Network (VSN) to dynamically weight features.

**Encoder Variables (Historical Drivers)**
*The model learns that historical irradiance at `ghi_rewa_mp` (Central India) and `PRECTOTCORR` (precipitation) are strong drivers of future patterns.*
![TFT VSN Encoder](./results/tft_vsn_solar_cuf_encoder_variables.png)

**Decoder Variables (Future Drivers)**
*For the 24-hour forecast horizon, the model heavily weights `ghi_bhadla_rj` (~60%) and `ghi_pavagada_ka`, proving that spatial weather fusion is critical for longer horizons.*
![TFT VSN Decoder](./results/tft_vsn_solar_cuf_decoder_variables.png)

**Attention Weights**
*The peaks at roughly `-24h` and `-48h` show the transformer actively learning to look at "the same time yesterday" and "the same time two days ago" to forecast tomorrow.*
![TFT Attention](./results/tft_vsn_solar_cuf_attention.png)

**Static Variables**
*The model's normalisation weights for the Capacity Utilization Factor (CUF).*
![TFT Static](./results/tft_vsn_solar_cuf_static_variables.png)

---

## Repository Structure

```text
india-solar-forecasting/
├── data/                  # Raw Excel and processed Parquet (git-ignored)
├── models/                # Saved LightGBM and TFT checkpoints (git-ignored)
├── results/               # All CSVs, SHAP plots, and TFT VSN plots
├── src/
│   ├── config.py          # Paths, dates, solar hub coordinates
│   ├── fetch_nasa_power.py# Pulls hourly API data & caches JSON
│   ├── align_datasets.py  # Merges 5-min/10-sec Grid-India data to hourly
│   ├── engineer_features.py# Physics, Lags, and Indian Calendar features
│   ├── evaluate.py        # RMSE, nRMSE, RRE, Skill Score metrics
│   ├── train_baselines.py # Persistence & LightGBM models
│   ├── run_ablation.py    # Feature group ablation runner
│   └── train_tft.py       # Probabilistic Temporal Fusion Transformer
└── requirements.txt
```


## How to Run the Pipeline
1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the data pipeline:
```bash
# Pulls NASA POWER weather (takes ~10 mins first time, cached after)
python -m src.fetch_nasa_power

# Merges Excel files + weather to hourly Parquet
python -m src.align_datasets

# Generates physics and lag features
python -m src.engineer_features
```

3. Run Models & Experiments:
```bash
# Trains LightGBM baselines and generates SHAP plots
python -m src.train_baselines

# Runs the A/B/C feature ablation study
python -m src.run_ablation

# Trains the Temporal Fusion Transformer (requires PyTorch)
python -m src.train_tft
```
