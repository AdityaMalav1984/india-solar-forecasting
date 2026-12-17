"""Audit timestamp evidence for Grid-India source files.

This deliberately does NOT assign IST automatically. Timezone-naive Excel
serials/timestamps cannot prove a timezone without source documentation.
"""
from __future__ import annotations

import re
from pathlib import Path
import pandas as pd

from src.config import RAW_DIR, PROCESSED_DIR, RESULTS_DIR

TZ_MARKERS = re.compile(r"(?:\bIST\b|\bUTC\b|\bGMT\b|Z$|[+-]\d{2}:?\d{2})", re.I)
DATE_HINTS = re.compile(r"date|time|timestamp|datetime|interval|block", re.I)


def inspect_excel(path: Path, lines: list[str]) -> None:
    lines.append(f"\nFILE: {path.name}")
    try:
        book = pd.ExcelFile(path)
    except Exception as exc:
        lines.append(f"  Could not open workbook: {type(exc).__name__}: {exc}")
        return

    lines.append(f"  Sheets: {book.sheet_names}")
    for sheet in book.sheet_names[:2]:
        try:
            preview = pd.read_excel(path, sheet_name=sheet, header=None, nrows=8)
        except Exception as exc:
            lines.append(f"  Sheet {sheet!r}: read error: {exc}")
            continue
        lines.append(f"  Sheet {sheet!r} first rows:")
        lines.append(preview.iloc[:, :min(8, len(preview.columns))].to_string(index=False, header=False))
        text_cells = [str(v) for v in preview.to_numpy().ravel() if pd.notna(v)]
        marked = [v for v in text_cells if TZ_MARKERS.search(v)]
        date_like = [v for v in text_cells if DATE_HINTS.search(v)]
        lines.append(f"  Explicit timezone-like values in preview: {marked[:12] or 'none found'}")
        lines.append(f"  Date/time-labelled cells in preview: {date_like[:12] or 'none found'}")


def main() -> None:
    lines = [
        "GRID-INDIA TIMESTAMP AUDIT",
        "===========================",
        "This report inventories timestamp evidence; it does not infer IST from solar shape.",
    ]

    parquet_path = PROCESSED_DIR / "aligned_grid_weather.parquet"
    if parquet_path.exists():
        aligned = pd.read_parquet(parquet_path)
        idx = aligned.index
        lines.extend([
            "\nPROCESSED ALIGNED DATASET",
            f"  Rows: {len(aligned):,}",
            f"  Index type: {type(idx).__name__}",
            f"  Index timezone: {getattr(idx, 'tz', None)}",
            f"  First timestamp: {idx.min()}",
            f"  Last timestamp: {idx.max()}",
            "  Note: a timezone-naive index is not proof that source time is IST.",
        ])
    else:
        lines.append(f"\nMissing processed file: {parquet_path}")

    if not RAW_DIR.exists():
        lines.append(f"\nRaw directory does not exist: {RAW_DIR}")
    else:
        source_files = sorted(
            p for p in RAW_DIR.rglob("*") if p.is_file() and p.suffix.lower() in {".xlsx", ".xlsm", ".xls"}
        )
        lines.append(f"\nRAW EXCEL FILES FOUND: {len(source_files)}")
        for path in source_files:
            inspect_excel(path, lines)

    lines.extend([
        "\nCONCLUSION",
        "----------",
        "The workbook preview and timezone-naive processed index cannot independently establish IST.",
        "A definitive confirmation requires an explicit timezone statement in the original NERLDC/Grid-India",
        "export documentation, workbook metadata/instructions, or written confirmation from the data provider.",
        "Do not append Asia/Kolkata localization to naive source timestamps as a claimed fact until that evidence is obtained.",
    ])

    report = "\n".join(lines)
    out = RESULTS_DIR / "grid_timezone_validation.txt"
    out.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
