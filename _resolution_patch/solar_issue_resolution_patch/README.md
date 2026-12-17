# Solar forecasting: resolve timestamp and matched-TFT issues

This patch addresses two separate outstanding items in `india-solar-forecasting`.

## A. Grid-India timestamp timezone

### What the sources prove

- Mendeley Data V2 (DOI `10.17632/y58jknpgs8.2`) identifies the source as NERLDC / Grid-India, but its public record does not specify the timezone of the exported `Time` / `Timestamp` field.
- CERC's Indian Electricity Grid Code 2023 defines a `Time Block` as starting at `00.00 Hours`, currently 15 minutes, but the definition does not itself state a timezone for this particular source export.
- The source workbook's timestamps are timezone-naive and `_osi_config` metadata did not carry an explicit `IST` or `UTC` marker in the inspected preview.

Therefore, neither the fact that this is Indian grid data nor the 00:00 time-block convention is enough to certify the timestamp field as IST.

### Run a physical consistency diagnostic

Copy `src/grid_timezone_physical_diagnostic.py` into the repository's `src` folder and run from the repository root:

```powershell
$envPath = "$env:USERPROFILE\python_envs\solar-repro-312"
& "$envPath\Scripts\python.exe" -m src.grid_timezone_physical_diagnostic
```

The script compares:

1. The mean solar-generation profile by stored clock hour.
2. Solar-generation correlation with NASA POWER irradiance when weather is sampled at the same stored time (`0h`, the current IST assumption), `+5.5h` (the UTC-labelled hypothesis mapped to India time), and `-5.5h` (control).

It writes:

- `results/grid_timezone_physical_diagnostic.txt`
- `results/grid_timezone_physical_diagnostic.csv`

**Interpretation:** a stored generation peak around 10:00–14:00 and best 0h irradiance alignment supports the IST interpretation. A peak around 05:00–09:00 and best +5.5h alignment supports the UTC interpretation. This is a physics-based diagnostic only. It is not a substitute for written confirmation from the source/provider and it does not modify timestamps.

### Obtain documentary confirmation

Send the request in `docs/request_grid_india_timezone_confirmation.md` to the dataset contact / data provider. Ask specifically whether the raw time values are IST or UTC, whether each time labels the start or end of an interval, and whether the convention is consistent across all sampling periods (5-minute, 10-second, and hourly files).

Until a written answer or original export configuration is obtained, the manuscript must describe the source timestamp convention as inferred/assumed, not independently confirmed.

## B. Timestamp-matched LightGBM–TFT comparison

### Why this needs retraining

The current `src/train_tft.py` writes aggregate per-seed metrics, but the previously reported run's checkpoints and row-level predictions are absent. Aggregate metrics alone cannot be joined to LightGBM by timestamp. This patch re-runs the existing TFT training function and exports P10/P50/P90 forecasts for each seed and horizon. It does not change the model architecture, feature lists, split rules, quantiles, or training hyperparameters.

The script is designed for the current repository implementation in which `src.train_tft` exposes:

- `prepare_df`
- `build_dataloaders`
- `run_single_seed(seed, df, max_epochs=15, t_mean=..., t_std=...)`

Before running, confirm your local `src/train_tft.py` matches the current repository implementation. If your local file has changed since the version reviewed, do not blindly replace it; compare its function signatures and target logic first.

### Step 1 — install the patch files

Copy these two files into your repository's `src` directory:

- `src/train_tft_matched.py`
- `src/compare_matched_tft.py`

Copy `src/grid_timezone_physical_diagnostic.py` as well for part A.

### Step 2 — confirm required inputs exist

From the repository root:

```powershell
Test-Path .\data\processed\model_ready_dataset.parquet
Test-Path .\results\baseline_test_predictions.csv
```

Both must return `True`. The LightGBM export must contain these fields:
`origin_time,target_time,Target,Horizon_h,y_true,pred_lgbm`.

### Step 3 — run the timezone diagnostic

```powershell
$envPath = "$env:USERPROFILE\python_envs\solar-repro-312"
& "$envPath\Scripts\python.exe" -m src.grid_timezone_physical_diagnostic
```

Keep the full console output and both files under `results/`.

### Step 4 — retrain the TFT seeds and save checkpoints + timestamp-level forecasts

```powershell
& "$envPath\Scripts\python.exe" -m src.train_tft_matched --seeds 42 1 2025 --max-epochs 15
```

This is a fresh run. It writes checkpoints to `models/tft_matched/` and writes:

- `results/tft_test_predictions.csv`
- `results/tft_run_metrics.csv`
- `results/tft_matched_run_metadata.json`

Do not delete `models/tft_matched/` until the matched comparison has been generated. The new predictions are tied to these newly saved checkpoints; do not combine them with older aggregate TFT metrics.

### Step 5 — compare only exact shared timestamps

```powershell
& "$envPath\Scripts\python.exe" -m src.compare_matched_tft
```

This matches on both `origin_time` and `target_time`, separately for each horizon and TFT seed. It verifies that:

- origin-to-target time separation equals the requested horizon;
- there are no duplicate forecast keys;
- the actual NGI labels from both model exports agree to `1e-8` absolute tolerance;
- metrics are computed after sorting the matched rows by forecast origin.

Outputs:

- `results/matched_lgbm_tft_metrics_by_seed.csv`
- `results/matched_lgbm_tft_summary.csv`
- `results/matched_lgbm_tft_predictions.csv`

The LightGBM and TFT P50 point forecasts are compared on the same rows. TFT P10/P90 calibration metrics (Pinball loss, PICP@80%, MPIW and quantile crossing) are also reported on those same matched rows. Report the matched N for each horizon; do not compare the old aggregate LightGBM N≈4,000 directly with the smaller TFT N.

### What to send back for verification

Send the complete contents of:

1. `results/grid_timezone_physical_diagnostic.txt`
2. `results/matched_lgbm_tft_metrics_by_seed.csv`
3. `results/matched_lgbm_tft_summary.csv`
4. `results/tft_matched_run_metadata.json`

Also send the final terminal output if any run fails. Do not update the manuscript's timezone claim or matched TFT table until these outputs have been checked.
