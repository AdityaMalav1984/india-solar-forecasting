"""Physical consistency check for Grid-India timestamp hypotheses.

This is a diagnostic, NOT documentary proof of the source timezone. It compares
raw Grid-India wall-clock timestamps (preserved in the merged processed file)
against the local solar-generation cycle and NASA POWER irradiance under
competing weather-time alignments.

Run from repository root:
    python -m src.grid_timezone_physical_diagnostic

The script does not modify or relocalize timestamps.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, RESULTS_DIR

CANDIDATE_WEATHER_OFFSETS_H = [-5.5, 0.0, 5.5]
RADIATION_COLUMNS = ["ALLSKY_SFC_SW_DWN", "CLRSKY_SFC_SW_DWN"]


def corr_pair(x: pd.Series, y: pd.Series, method: str) -> float:
    pair = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna()
    if len(pair) < 100 or pair["x"].nunique() < 2 or pair["y"].nunique() < 2:
        return float("nan")
    return float(pair["x"].corr(pair["y"], method=method))


def get_weather_at_shifted_times(
    weather: pd.Series, grid_times: pd.DatetimeIndex, offset_hours: float
) -> pd.Series:
    """For Grid wall time t, sample weather at t + offset_hours."""
    wanted = grid_times + pd.to_timedelta(offset_hours, unit="h")
    combined = weather.index.union(wanted).sort_values()
    interpolated = weather.reindex(combined).interpolate(method="time", limit_area="inside")
    vals = interpolated.reindex(wanted).to_numpy(dtype=float)
    return pd.Series(vals, index=grid_times, name=weather.name)


def main() -> None:
    candidate_paths = [
        PROCESSED_DIR / "model_ready_dataset.parquet",
        PROCESSED_DIR / "aligned_grid_weather.parquet",
    ]
    data_path = next((path for path in candidate_paths if path.exists()), None)
    if data_path is None:
        raise FileNotFoundError(
            "Could not find data/processed/model_ready_dataset.parquet or "
            "data/processed/aligned_grid_weather.parquet. Run the data pipeline first."
        )

    df = pd.read_parquet(data_path)
    if not isinstance(df.index, pd.DatetimeIndex):
        if "timestamp" in df.columns:
            df = df.set_index(pd.to_datetime(df.pop("timestamp")))
        else:
            raise TypeError("Processed dataset needs a DatetimeIndex or timestamp column.")
    if df.index.tz is not None:
        raise ValueError(
            "This diagnostic expects source wall-clock timestamps to remain timezone-naive; "
            "do not strip an existing timezone and continue. Inspect the upstream conversion first."
        )
    df = df.sort_index()
    if df.index.has_duplicates:
        raise ValueError("Duplicate timestamps found in processed data.")

    required = ["solar_mw"] + [c for c in RADIATION_COLUMNS if c in df.columns]
    if "solar_mw" not in df.columns or len(required) < 2:
        raise ValueError(
            "Need solar_mw and at least one NASA radiation column "
            f"({', '.join(RADIATION_COLUMNS)}); found columns={list(df.columns)}"
        )

    solar = pd.to_numeric(df["solar_mw"], errors="coerce")
    profile = solar.groupby(df.index.hour).mean().reindex(range(24))
    peak_hour = int(profile.idxmax())
    top_hours = profile.sort_values(ascending=False).head(6)
    peak_profile = ", ".join(f"{int(hour):02d}:00" for hour in top_hours.index)

    lines = [
        "GRID-INDIA TIMESTAMP PHYSICAL-CONSISTENCY DIAGNOSTIC",
        "====================================================",
        f"Input: {data_path}",
        f"Rows: {len(df):,}",
        f"Timestamp range: {df.index.min()} to {df.index.max()}",
        f"Index timezone metadata: {df.index.tz} (naive)",
        "",
        "A. Solar-generation wall-clock profile",
        f"Mean solar generation peaks at hour {peak_hour:02d}:00 in the stored timestamp labels.",
        f"Six highest mean-generation hours: {peak_profile}",
        "Interpretation: a midday peak is consistent with IST-labelled local time; a peak near 06:00-08:00 is more consistent with UTC-labelled timestamps for an India-wide fleet.",
        "This is a physical plausibility check, not an authoritative timezone declaration.",
        "",
        "B. Solar generation vs NASA POWER irradiance under candidate alignments",
        "For each candidate, compare Grid value at wall-clock t with weather at t + offset.",
        "  offset 0h: Grid timestamp interpreted as IST (current pipeline assumption).",
        "  offset +5.5h: Grid timestamp interpreted as UTC, then mapped to IST.",
        "  offset -5.5h: diagnostic opposite-shift control.",
        "",
    ]

    rows = []
    for col in [c for c in RADIATION_COLUMNS if c in df.columns]:
        weather = pd.to_numeric(df[col], errors="coerce")
        for offset in CANDIDATE_WEATHER_OFFSETS_H:
            shifted = get_weather_at_shifted_times(weather, df.index, offset)
            # Restrict to generating hours so the large shared nighttime-zero
            # region does not dominate the correlation.
            mask = solar.notna() & shifted.notna() & (solar > 0.0) & (shifted > 1.0)
            x = solar[mask]
            y = shifted[mask]
            rows.append({
                "radiation_variable": col,
                "weather_offset_hours": offset,
                "n_daylight_pairs": int(mask.sum()),
                "pearson_r": corr_pair(x, y, "pearson"),
                "spearman_r": corr_pair(x, y, "spearman"),
            })

    metrics = pd.DataFrame(rows)
    if not metrics.empty:
        for col in metrics["radiation_variable"].unique():
            lines.append(f"{col}:")
            part = metrics[metrics.radiation_variable == col].sort_values("weather_offset_hours")
            for _, row in part.iterrows():
                lines.append(
                    f"  offset {row.weather_offset_hours:+4.1f}h | "
                    f"N={int(row.n_daylight_pairs):,} | "
                    f"Pearson r={row.pearson_r:.4f} | Spearman r={row.spearman_r:.4f}"
                )
            best = part.loc[part["spearman_r"].idxmax()]
            lines.append(
                f"  Highest Spearman alignment: {best.weather_offset_hours:+.1f}h "
                f"(r={best.spearman_r:.4f})"
            )
            lines.append("")

    lines.extend([
        "C. Decision rule and limitation",
        "If the stored solar profile peaks around 10:00-14:00 and the strongest irradiance alignment is 0h, the physical evidence supports (but does not prove) the IST interpretation.",
        "If the profile peaks around 05:00-09:00 and +5.5h alignment is strongest, the UTC interpretation deserves investigation.",
        "A source workbook with timezone-naive cells cannot itself establish the timezone. Final documentary confirmation must come from the data provider or the original PI export configuration.",
        "No timestamps were shifted, localized, or rewritten by this script.",
    ])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = RESULTS_DIR / "grid_timezone_physical_diagnostic.txt"
    csv_path = RESULTS_DIR / "grid_timezone_physical_diagnostic.csv"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    metrics.to_csv(csv_path, index=False)
    print("\n".join(lines))
    print(f"\nSaved report: {report_path}")
    print(f"Saved metrics: {csv_path}")


if __name__ == "__main__":
    main()
