# Multi-Horizon Solar & Net-Load Forecasting for the Indian Power Grid

Reproducible pipeline for 1h/6h/24h **solar (NGI)** and **net-load** forecasting on the Indian grid.

---

## 📊 Data Sources

### Grid-India (POSOCO) — Mendeley `10.17632/y58jknpgs8.2`
- **Span:** Sept 2021 – Jun 2025
- **Raw resolution:** 5-min (2021–2022) and 10-sec (2023) SCADA; hourly (2024–2025)
- **Aggregation:** Sample-and-hold → 1-min → 1-hour. Hourly values are only retained if **≥80% minute coverage** is achieved. Gaps >3h become `NaN`.
- **Targets:**
  - `solar_ngi = solar_mw / solar_cap_proxy` (see §NGI below)
  - `net_load_mw = demand_mw − solar_mw − wind_mw`
- **Target imputation:** **None.** Missing targets remain `NaN` and are excluded from training/evaluation.

### NASA POWER — Hourly Point API
- **Source params:** `ALLSKY_SFC_SW_DWN`, `CLRSKY_SFC_SW_DWN`, `ALLSKY_KT`, `T2M`, `RH2M`, `WS10M`, `PRECTOTCORR`
- **Spatial fusion:** Weighted average of 5 hubs (Bhadla 30%, Khavda 25%, Pavagada 20%, Rewa 12%, Kurnool 13%). Weights are renormalized per row over available hubs; `NaN` preserved if all hubs missing.
- **SZA:** Not provided by NASA at hourly resolution. Computed locally via `pvlib` at each hub, then capacity-weighted to a fleet average. `daylight_fraction` = weighted fraction of hubs with SZA < 88°.
- **Interval alignment:** NASA timestamps mark the **start** of each UTC hour. After UTC→IST conversion, intervals are 15-min upsampled and averaged to IST hourly blocks (interval-overlap approximation). A 30-minute residual offset is documented as a methodological limitation.
- **Weather imputation:** Causal forward-fill only (≤3h) for covariates. Radiation columns kept as `NaN` until nighttime handling; nighttime irradiance is set to `0.0` physically.

---

## 🎯 NGI (Normalized Generation Index)

True installed capacity is not published hourly. We use a **30-day trailing 99th-percentile proxy** (requires 720 warm-up hours, shift-1 to prevent same-row leakage).

**Origin-aligned target (used by all models at evaluation):**

$$
\text{NGI}_{t,h} = \frac{\text{SolarMW}_{t+h}}{\text{CapacityProxy}_t}
$$

Where `CapacityProxy_t` is available strictly *before* the forecast issue time `t`.

- **LightGBM / ablation:** target constructed as `solar_mw.shift(-h) / solar_cap_proxy` (origin-aligned).
- **TFT:** predicts raw `solar_mw`; NGI is recovered post-hoc by dividing by `solar_cap_proxy` at the encoder boundary (forecast origin) of each decoder window.

---

## ⚠️ Oracle-Weather Upper Bound

NASA POWER provides **reanalysis** (retrospective best-estimate), not issued NWP forecasts. Using target-time weather constitutes an **oracle-weather upper bound**, not an operational forecast. Real deployment requires archived NWP issue-time forecasts.

---

## 🧪 Train / Val / Test Splits

| Split | Target-time range |
|---|---|
| Train | ≤ `2023-12-31 23:00` |
| Val   | `2024-01-01 00:00` → `2024-12-31 23:00` |
| Test  | `2025-01-01 00:00` → `2025-06-30 23:00` |

Splits are **by target timestamp**, not by forecast origin.

---

## 🧩 TFT Sequence Handling

- Rows dropped (any NaN in features/targets) → segments identified by index-gap.
- Segments shorter than `72 + 24 + 10 = 106h` dropped.
- Segments not present in training dropped (prevents unseen group encoders).
- Val/test built via `min_prediction_idx` on the truncated full dataframe → **72-hour encoder history preserved across split boundaries.**
- `allow_missing_timesteps=False` (contiguity guaranteed by segment filtering).

---

## 🧪 Baselines

- **Persistence:** `ŷ_{t+h} = y_t` (last observation).
- **Seasonal-Naive:** `ŷ_{t+h} = y_{t+h-24}` (same hour yesterday).
- **LightGBM:** Direct multi-horizon, oracle-weather features.

Baselines are evaluated as standalone models — no self-skill score.

---

## 📏 Metrics

All metrics reject empty, length-mismatched, or non-finite inputs.

- **RMSE / MAE / nRMSE** — `nRMSE_% = RMSE / norm × 100`; `norm=1.0` for NGI, `tr_mean(|net_load|)` for net load.
- **RRE** — MAE of 1-hour differences, computed **only** on consecutive hourly timestamps.
- **Forecast Skill Score** — vs Persistence: `S = 1 − RMSE_model / RMSE_persist`.
- **Quantile metrics (TFT)** — Pinball loss, PICP@80%, MPIW, quantile crossing %.

---

## 📂 Repository

```text
india-solar-forecasting/
├── src/
│   ├── config.py
│   ├── preflight.py          # Reusable assertions
│   ├── fetch_nasa_power.py
│   ├── align_datasets.py
│   ├── engineer_features.py
│   ├── evaluate.py
│   ├── train_baselines.py
│   ├── run_ablation.py
│   └── train_tft.py
├── tests/
│   └── test_pipeline.py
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
