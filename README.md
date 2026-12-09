# Multi-Horizon Solar & Net-Load Forecasting for the Indian Power Grid

Reproducible pipeline for 1h/6h/24h **solar (NGI)** and **net-load** forecasting.

---

## 📊 Data Sources

### Grid-India (POSOCO) — Mendeley `10.17632/y58jknpgs8.2`
- **Span:** Sept 2021 – Jun 2025.
- **Raw resolution:** mixed 5-min (2021–2022), 10-sec (2023), hourly (2024–2025).
- **Frequency-aware aggregation:** per-file median delta selects the path. Sub-hourly files are 1-min resampled (bounded ffill = source frequency), then hourly-averaged requiring ≥80% minute coverage. Hourly files must be hour-beginning aligned; misaligned hourly timestamps raise `ValueError` (no silent dropping).
- **Targets:** `solar_ngi`, `net_load_mw = demand − solar − wind`.
- **Target imputation:** **None.** Missing targets stay NaN.
- **Duplicate policy:** conflicting observed values at identical timestamps raise `ValueError`; identical or complementary-NaN duplicates resolved deterministically.

### NASA POWER — Hourly Point API
- **Spatial fusion:** weighted average of 5 hubs (Bhadla 30%, Khavda 25%, Pavagada 20%, Rewa 12%, Kurnool 13%). Missing hubs renormalized per row.
- **SZA:** computed locally via `pvlib` per hub, capacity-weighted.
- **Daylight:** `daylight_fraction` = weighted fraction of hubs with SZA < 88°; `all_hubs_dark` = fleet dark constraint (applied identically to LightGBM, Persistence, Seasonal-Naive, and TFT predictions).
- **Interval alignment:** UTC hour-start → IST (timestamps at :30 enforced), 15-min upsample with `ffill(limit=MAX_WEATHER_GAP_HOURS * 4)` (= 12 bins = 3 h), then hourly mean.
- **Weather imputation:** radiation daylight-safe (nighttime NaN → 0; daytime NaN → ffill only from daytime values); temperature/humidity/wind causal ffill ≤ 3h; **precipitation never forward-filled**.

---

## 🧪 Train / Validation / Test Splits

Splits are by **target timestamp**, not forecast origin.

| Split | Target timestamp range |
|---|---|
| Training | until `2023-12-31 23:00` |
| Validation | `2024-01-01 00:00` → `2024-12-31 23:00` |
| Testing | `2025-01-01 00:00` → `2025-06-30 23:00` |

---

## 🎯 NGI (Normalized Generation Index)

30-day trailing 99th-percentile proxy (720h warm-up, shift-1).

**Origin-aligned target (all models):**
$$\text{NGI}_{t,h} = \text{SolarMW}_{t+h} / \text{CapacityProxy}_t$$

### ⚠️ Training Objective vs Evaluation Target

| Model | Training loss | Evaluation |
|---|---|---|
| LightGBM / Ablation | Origin-aligned NGI | Origin-aligned NGI |
| TFT | **Raw `solar_mw`** (quantile loss) | Origin-aligned NGI (predicted MW ÷ origin `cap_proxy`) |

TFT is formulated to forecast raw MW, which is then converted to the origin-aligned NGI scale for a common-scale evaluation alongside the other models. The training objectives are not identical — this is a documented methodological limitation.

---

## ⚠️ Oracle-Weather Upper Bound

NASA POWER = retrospective reanalysis, not issued NWP. Target-time weather = **oracle-weather upper bound**, not operational accuracy.

---

## 🧩 TFT Sequence Handling

- Rows with missing required features/targets are excluded.
- Continuous hourly segments identified via index gaps; segments < 106h dropped.
- Each segment gets a **unique group ID**.
- Group encoders **pre-fitted on all valid segment IDs**, passed via `"__group_id__group_id"` (PyTorch Forecasting 1.0.0 internal key). **No unseen-segment collapse.**
- `static_group = "india"` provides a single shared normalization group.
- Training data truncated at training boundary. Val/test retain historical context for encoder windows.
- `allow_missing_timesteps = False`.
- Decoder boundaries enforced via `assert_decoder_boundary` (uses `ds.decoded_index["time_idx_first_prediction"]` / `["time_idx_last"]`, with both min and max bounds).

---

## 🧪 Baselines

- **Persistence:** `ŷ_{t+h} = y_t`.
- **Seasonal-Naive:** `ŷ_{t+h} = y_{t+h-24}`.
- **LightGBM:** direct multi-horizon on origin-aligned NGI.

All three receive the **same `all_hubs_dark` zero constraint** before evaluation (for solar targets), so no model is unfairly advantaged or disadvantaged by post-processing. Baselines are reported standalone (no self-skill).

---

## 📏 Metrics

- **RMSE / MAE / nRMSE:** `norm = 1.0` (NGI); `norm = mean(|train target|)` (net load).
- **RRE:** strict 1-hour consecutive-pair MAE.
- **Forecast Skill:** `1 − RMSE_model / RMSE_persist`.
- **Quantile (TFT):** Pinball, PICP@80%, MPIW, quantile crossing %, valid count.

All metrics reject empty, length-mismatched, or non-finite inputs.

---

## 📂 Structure

```text
india-solar-forecasting/
├── src/
│   ├── config.py
│   ├── targets.py
│   ├── preflight.py
│   ├── fetch_nasa_power.py
│   ├── align_datasets.py
│   ├── engineer_features.py
│   ├── evaluate.py
│   ├── train_baselines.py
│   ├── run_ablation.py
│   └── train_tft.py
├── tests/test_pipeline.py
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
