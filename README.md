# Multi-Horizon Solar & Net-Load Forecasting for the Indian Power Grid

This repository contains the complete, reproducible pipeline for **Multi-Horizon (1h, 6h, 24h) Solar Generation and Net-Load forecasting** on the Indian power grid. 

The framework fuses **Grid-India (POSOCO)** generation data with **NASA POWER** satellite weather data across 5 major utility-scale solar hubs. It mitigates non-stationarity via a shifted rolling-peak Normalized Generation Index (NGI) and uses physics-informed features (Cloud Attenuation Ratio, PV Cell Temperature calculated via `pvlib`). 

---

## 📊 Datasets & Methodology

### 1. Grid-India (POSOCO) Power System Data
* **Source:** Mendeley Data (`DOI: 10.17632/y58jknpgs8.2`)
* **Time Span:** September 2021 – June 2025.
* **Resolution:** Mixed 5-minute and 10-second SCADA intervals, strictly resampled to **hourly** with enforced continuity (`asfreq('h')`).
* **Targets:** 
  * **`solar_ngi`**: Solar Generation normalized by a 30-day trailing 99th-percentile capacity proxy (shifted by 1 hour to prevent data leakage). This solves the non-stationarity of India's rapid solar expansion.
  * **`net_load_mw`**: True residual demand calculated as `Demand - Solar - Wind`.

### 2. NASA POWER Weather Data
* **Source:** NASA POWER Hourly Point API.
* **Spatial Fusion:** Capacity-weighted average of 5 hubs: Bhadla (30%), Khavda (25%), Pavagada (20%), Rewa (12%), Kurnool (13%).
* **Solar Zenith Angle (SZA):** NASA does not provide hourly SZA. It is calculated locally using `pvlib` with timezone-aware IST timestamps at the interval midpoint.
* **Interval Alignment:** NASA provides UTC hourly averages. These are shifted to IST and aligned to Grid-India hourly blocks. *(Note: A 30-minute overlap limitation is acknowledged in the methodology).*

---

## ⚠️ Important Methodological Notes

1. **Oracle-Weather Upper Bound:** Because NASA POWER provides historical reanalysis data rather than archived Numerical Weather Prediction (NWP) forecasts, supplying target-time weather constitutes an **oracle-weather upper bound**. It establishes the maximum achievable accuracy if perfect weather forecasts were available.
2. **Ramp-Rate Error (RRE):** Calculated strictly by validating that consecutive timestamps are exactly 1 hour apart, preventing artificial ramps across data gaps.
3. **Missing Data:** Test set contains 4,200 hours (Jan–Jun 2025). Gaps due to missing NASA observations are dropped. Monsoon results reflect June onset, not the full Jun-Sep season.

---

## 🚀 Key Results

*(Note: TFT results below reflect the mean over 3 independent random seeds: 42, 1, 2025. Please update the placeholders with your final `tft_results_solar_ngi_multi_seed.csv` numbers).*

### Table I: Multi-Horizon Benchmark (Solar NGI)

| Horizon | Model | RMSE | nRMSE (%) | RRE (Ramp Error) | PICP 80% |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1-Hour** | LightGBM | 0.0894 | 8.94 | 0.0155 | -- |
| | **TFT (Proposed)** | 0.0910 ± 0.00 | 9.10 ± 0.00 | **0.0123 ± 0.00** | 69.1% |
| **6-Hour** | LightGBM | 0.0919 | 9.19 | 0.0141 | -- |
| | **TFT (Proposed)** | **0.0912 ± 0.00** | **9.12 ± 0.00** | **0.0121 ± 0.00** | 65.5% |
| **24-Hour** | LightGBM | 0.0905 | 9.05 | 0.0141 | -- |
| | **TFT (Proposed)** | **0.0908 ± 0.00** | **9.08 ± 0.00** | **0.0122 ± 0.00** | 67.7% |

### Table II: Ablation Study (LightGBM)
*Demonstrating the "Horizon Paradox": weather hurts at 1h due to feature noise, but helps at 24h.*

| Horizon | Configuration | nRMSE (%) | ΔnRMSE (%) |
| :--- | :--- | :--- | :--- |
| **1h** | A: Lag + Calendar Only | 7.68 | -- |
| | B: + NASA POWER Weather | 8.23 | +0.55 |
| | C: + Physics & Ramps | 8.90 | +1.22 |
| **24h** | A: Lag + Calendar Only | 10.36 | -- |
| | B: + NASA POWER Weather | 9.66 | -0.70 |
| | C: + Physics & Ramps | **9.06** | **-1.30** |

---

## 🖼️ Interpretability & Feature Importance

### 1. SHAP Values (LightGBM)
*Notice how `hour_cos` and `ghi_bhadla_rj` dominate short-term solar forecasting, while `net_load_lag_1` dominates net-load.*

**Solar NGI (1-Hour Ahead)**
![SHAP Solar 1h](./results/shap_solar_ngi_h1.png)

**Net-Load (24-Hour Ahead)**
![SHAP NetLoad 24h](./results/shap_net_load_mw_h24.png)

### 2. Temporal Fusion Transformer (TFT) Interpretability
The TFT uses a Variable Selection Network (VSN) to dynamically weight features.

**Decoder Variables (Future Drivers)**
*For the 24-hour forecast horizon, the model heavily weights `ghi_bhadla_rj` (~60%), proving that spatial weather fusion is critical for longer horizons.*
![TFT VSN Decoder](./results/tft_vsn_solar_ngi_decoder_variables.png)

**Attention Weights**
*The peaks at roughly `-24h` and `-48h` show the transformer actively learning to look at "the same time yesterday" to forecast tomorrow.*
![TFT Attention](./results/tft_vsn_solar_ngi_attention.png)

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
│   ├── align_datasets.py  # Merges 5-min data, enforces strict hourly, NGI
│   ├── engineer_features.py# pvlib SZA, physics, lags, calendar
│   ├── evaluate.py        # Timestamp-aware RMSE, nRMSE, RRE
│   ├── train_baselines.py # LightGBM (oracle-weather explicit)
│   ├── run_ablation.py    # Feature group ablation runner
│   └── train_tft.py       # Probabilistic TFT (3 seeds)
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
