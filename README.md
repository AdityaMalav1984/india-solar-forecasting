# India Solar & Net-Load Forecasting

This repository contains the code and data pipeline for **Multi-Horizon Solar and Net-Load Forecasting for the Indian Power Grid**.

## Pipeline
1. **Data Ingestion (`src/fetch_nasa_power.py`)**: Pulls hourly weather data from NASA POWER for 5 major Indian solar hubs.
2. **Alignment (`src/align_datasets.py`)**: Merges Grid-India (POSOCO) 5-minute/10-second data with NASA weather, resamples to hourly, and computes Capacity Utilization Factor (CUF).
3. **Feature Engineering (`src/engineer_features.py`)**: Generates physics features (Cloud Attenuation Ratio, PV Cell Temp) and autoregressive lags.
4. **Baselines (`src/train_baselines.py`)**: Trains Tier 1 (Persistence) and Tier 2 (LightGBM) models.
5. **Ablation (`src/run_ablation.py`)**: Tests the value of Weather vs. Physics features.
6. **Deep Learning (`src/train_tft.py`)**: Trains a Temporal Fusion Transformer with P10/P50/P90 quantile forecasting.

## How to Run
```bash
pip install -r requirements.txt
python -m src.fetch_nasa_power
python -m src.align_datasets
python -m src.engineer_features
python -m src.train_baselines
python -m src.run_ablation
python -m src.train_tft

