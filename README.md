# Multi-Horizon Solar & Net-Load Forecasting for the Indian Power Grid

This repository contains the complete, reproducible pipeline for **Multi-Horizon (1h, 6h, 24h) Solar Generation and Net-Load forecasting** on the Indian power grid. 

The framework fuses **Grid-India (POSOCO)** generation data with **NASA POWER** satellite weather data across 5 major utility-scale solar hubs. It mitigates non-stationarity via a shifted rolling-peak Normalized Generation Index (NGI) and uses physics-informed features (Cloud Attenuation Ratio, PV Cell Temperature calculated via `pvlib`). 

---

## 📊 Datasets & Methodology

### 1. Grid-India (POSOCO) Power System Data
* **Source:** Mendeley Data (`DOI: 10.17632/y58jknpgs8.2`)
* **Time Span:** September 2021 – June 2025.
* **Resolution:** Mixed 5-minute and 10-second SCADA intervals, strictly resampled to **hourly**.
* **Targets:** 
  * **`solar_ngi`**: Solar Generation normalized by a 30-day trailing 99th-percentile capacity proxy (shifted by 1 hour to prevent data leakage). This solves the non-stationarity of India's rapid solar expansion.
  * **`net_load_mw`**: True residual demand calculated as `Demand - Solar - Wind`.

### 2. NASA POWER Weather Data
* **Source:** NASA POWER Hourly Point API.
* **Spatial Fusion:** Capacity-weighted average of 5 hubs: Bhadla (30%), Khavda (25%), Pavagada (20%), Rewa (12%), Kurnool (13%).
* **Solar Zenith Angle (SZA):** Calculated locally using `pvlib` with timezone-aware IST timestamps at the interval midpoint.
* **Interval Alignment:** NASA provides UTC hourly averages. These are shifted to IST and aligned to Grid-India hourly blocks. *(Note: A 30-minute overlap limitation is acknowledged).*

---

## ⚠️ Important Methodological Notes

1. **Oracle-Weather Upper Bound:** Because NASA POWER provides historical reanalysis data rather than archived Numerical Weather Prediction (NWP) forecasts, supplying target-time weather constitutes an **oracle-weather upper bound**. It establishes the maximum achievable accuracy if perfect weather forecasts were available.
2. **Ramp-Rate Error (RRE):** Calculated strictly by validating that consecutive timestamps are exactly 1 hour apart, preventing artificial ramps across data gaps.
3. **Missing Data:** Gaps due to missing NASA observations or grid outages are preserved as `NaN` in the dataframe, and the `time_idx` for TFT is computed using epoch-time to ensure exact hourly continuity.

---

## 🚀 Key Results

*(Placeholder: Run the pipeline to generate `results/baseline_summary.csv` and `results/tft_results_solar_ngi_multi_seed.csv` to populate these tables).*

### Table I: Multi-Horizon Benchmark (Solar NGI)

| Horizon | Model | RMSE | nRMSE (%) | RRE (Ramp Error) | PICP 80% |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1-Hour** | LightGBM | TBD | TBD | TBD | -- |
| | **TFT (Proposed)** | TBD | TBD | TBD | TBD |
| **6-Hour** | LightGBM | TBD | TBD | TBD | -- |
| | **TFT (Proposed)** | TBD | TBD | TBD | TBD |
| **24-Hour** | LightGBM | TBD | TBD | TBD | -- |
| | **TFT (Proposed)** | TBD | TBD | TBD | TBD |

### Table II: Ablation Study (LightGBM)

| Horizon | Configuration | nRMSE (%) | ΔnRMSE (%) |
| :--- | :--- | :--- | :--- |
| **1h** | A: Lag + Calendar Only | TBD | -- |
| | B: + NASA POWER Weather | TBD | TBD |
| | C: + Physics & Ramps | TBD | TBD |
| **24h** | A: Lag + Calendar Only | TBD | -- |
| | B: + NASA POWER Weather | TBD | TBD |
| | C: + Physics & Ramps | TBD | TBD |

---

## 🖼️ Interpretability & Feature Importance

*(Placeholder: Insert SHAP and VSN plots here after running the models)*
![TFT VSN Decoder](./results/tft_vsn_solar_ngi_decoder_variables.png)

---

## 📂 Repository Structure

```text
india-solar-forecasting/
├── data/                  # Raw Excel and processed Parquet (git-ignored)
├── models/                # Saved LightGBM and TFT checkpoints (git-ignored)
├── results/               # All CSVs, SHAP plots, and TFT VSN plots
├── src/
│   ├── config.py          # Paths, dates, solar hub coordinates
│   ├── fetch_nasa_power.py# Pulls hourly API data & calculates UTC->IST
│   ├── align_datasets.py  # Merges data, enforces strict hourly, NGI
│   ├── engineer_features.py# pvlib SZA, physics, lags, calendar
│   ├── evaluate.py        # Timestamp-aware RMSE, nRMSE, RRE
│   ├── train_baselines.py # LightGBM (oracle-weather explicit)
│   ├── run_ablation.py    # Feature group ablation runner
│   └── train_tft.py       # Probabilistic TFT (3 seeds, epoch time_idx)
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
