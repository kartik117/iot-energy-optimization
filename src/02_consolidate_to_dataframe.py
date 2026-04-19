"""
02_consolidate_to_dataframe.py
------------------------------
Reads all downloaded JSON telemetry files, flattens the nested 'devices'
dict, and consolidates everything into a single time-sorted DataFrame
saved as both CSV and Parquet.

Usage:
    python src/02_consolidate_to_dataframe.py
"""

import json
import pandas as pd
from pathlib import Path

# Optional progress bar - falls back gracefully if tqdm not installed
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, desc=""):
        total = len(iterable) if hasattr(iterable, "__len__") else None
        for i, item in enumerate(iterable):
            if total and i % max(1, total // 20) == 0:
                print(f"  {desc}: {i}/{total}")
            yield item

# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------
RAW_JSON_DIR = Path(__file__).parent.parent / "data" / "raw_json"
PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
CSV_OUTPUT = PROCESSED_DIR / "telemetry_consolidated.csv"
PARQUET_OUTPUT = PROCESSED_DIR / "telemetry_consolidated.parquet"
# -----------------------------------------------------------------------------


def flatten_record(record: dict) -> dict:
    """Flattens a single telemetry JSON record:
       - Lifts nested 'devices' dict into top-level columns
       - Drops the 'rooms' list (not useful for ML)
       - Keeps laundry_state as a categorical string
    """
    devices = record.pop("devices", {})
    record.pop("rooms", None)  # drop room list - not needed for ML

    # Merge device keys into top level
    for device_name, power in devices.items():
        record[device_name] = power

    return record


def consolidate_json_files():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    json_files = sorted(RAW_JSON_DIR.glob("*.json"))
    if not json_files:
        print(f"ERROR: No JSON files found in {RAW_JSON_DIR}")
        print("Run 01b_download_sample_from_s3.py first.")
        return

    print(f"Found {len(json_files)} JSON files. Consolidating...")

    records = []
    skipped = 0

    for json_file in tqdm(json_files, desc="Reading JSONs"):
        try:
            with open(json_file, "r") as f:
                rec = json.load(f)
            records.append(flatten_record(rec))
        except (json.JSONDecodeError, KeyError) as e:
            skipped += 1
            continue

    if not records:
        print("ERROR: No valid records parsed.")
        return

    df = pd.DataFrame(records)

    # Parse timestamps and sort chronologically
    df["timestamp"] = pd.to_datetime(df["timestamp_iso"])
    df = df.drop(columns=["timestamp_iso"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Set timestamp as index
    df = df.set_index("timestamp")

    print("\n" + "=" * 60)
    print("DATAFRAME SUMMARY")
    print("=" * 60)
    print(f"Total records: {len(df):,}")
    print(f"Skipped bad records: {skipped}")
    print(f"Date range: {df.index.min()}  -->  {df.index.max()}")
    print(f"Duration: {df.index.max() - df.index.min()}")
    print(f"Columns ({len(df.columns)}): {list(df.columns)}")
    print("\nSample rows:")
    print(df.head(3))
    print("\nNumeric summary:")
    print(df.describe().round(3))

    # Save both formats
    df.to_csv(CSV_OUTPUT)
    print(f"\n  CSV saved: {CSV_OUTPUT}  ({CSV_OUTPUT.stat().st_size / 1024:.1f} KB)")

    try:
        df.to_parquet(PARQUET_OUTPUT)
        print(f"  Parquet saved: {PARQUET_OUTPUT}  ({PARQUET_OUTPUT.stat().st_size / 1024:.1f} KB)")
    except ImportError:
        print("  Parquet NOT saved (install pyarrow to enable). CSV is sufficient.")

    print("=" * 60)


if __name__ == "__main__":
    consolidate_json_files()