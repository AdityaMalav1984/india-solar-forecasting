import pandas as pd
from src.config import RAW_DIR


def inspect_files():
    # 1. Skip temporary Excel lock files
    files = [p for p in sorted(RAW_DIR.glob("*.xlsx")) if not p.name.startswith("~$")]
    if not files:
        print(f"No .xlsx files found in {RAW_DIR}")
        return

    print(f"Found {len(files)} files in {RAW_DIR}\n")

    for p in files:
        print(f"==================================================")
        print(f"File: {p.name}")
        try:
            # Get all sheet names
            xls = pd.ExcelFile(p)
            sheets = xls.sheet_names
            
            # Find the data sheet (usually 'Sheet1', skipping '_osi_config')
            data_sheet = "Sheet1" if "Sheet1" in sheets else sheets[-1]
            print(f"  Sheets in file: {sheets} | Reading: {data_sheet!r}")
            
            # Read first 5 rows to see the structure
            hdr = pd.read_excel(p, sheet_name=data_sheet, header=None, nrows=5)
            
            print("  --- First 5 rows of data ---")
            for i in range(min(5, len(hdr))):
                row_vals = [str(v) for v in hdr.iloc[i].tolist()]
                # Truncate long strings for clean printing
                row_vals = [v[:30] + "..." if len(v) > 30 else v for v in row_vals]
                print(f"    Row {i}: {row_vals}")
                
        except Exception as e:
            print(f"  ❌ Error reading {p.name}: {e}")
        print()


if __name__ == "__main__":
    inspect_files()