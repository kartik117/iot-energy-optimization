"""
04_feature_engineering.py
-------------------------
Builds an ML-ready feature set from the consolidated telemetry.

Usage:
    python src/04_feature_engineering.py
"""

import pandas as pd
import numpy as np
from pathlib import Path

PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
INPUT_CSV = PROCESSED_DIR / "telemetry_consolidated.csv"
OUTPUT_CSV = PROCESSED_DIR / "telemetry_features.csv"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_index()

    # Time features (cyclical encoding)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour_of_day"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour_of_day"] / 24)
    df["dow"] = df.index.dayofweek
    df["dow_sin"] = np.sin(2 * np.pi * df["dow"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dow"] / 7)

    # Temperature features
    df["temp_delta"] = df["setpoint_temp_c"] - df["inside_temp_c"]
    df["temp_gradient"] = df["inside_temp_c"] - df["outside_temp_c"]

    # Lag features
    for lag in [1, 2, 3, 6, 12]:
        df[f"power_lag_{lag}"] = df["total_power_kw"].shift(lag)

    # Rolling window features
    for window in [3, 12, 36]:
        df[f"power_roll_mean_{window}"] = df["total_power_kw"].shift(1).rolling(window).mean()
        df[f"power_roll_std_{window}"] = df["total_power_kw"].shift(1).rolling(window).std()

    # One-hot encoding for laundry_state
    if "laundry_state" in df.columns:
        laundry_dummies = pd.get_dummies(df["laundry_state"], prefix="laundry").astype(int)
        df = pd.concat([df, laundry_dummies], axis=1)

    initial = len(df)
    df = df.dropna()
    print(f"Dropped {initial - len(df)} rows with NaN (from lag/rolling features)")

    return df


def main():
    print(f"Loading {INPUT_CSV}")
    df = pd.read_csv(INPUT_CSV, parse_dates=["timestamp"], index_col="timestamp")
    print(f"  Input: {len(df):,} rows x {len(df.columns)} cols")

    df_feat = engineer_features(df)

    drop_cols = ["home_id", "season", "laundry_state", "peak_threshold_kw",
                 "est_cost_usd_per_hour", "peak_violation"]
    df_feat = df_feat.drop(columns=[c for c in drop_cols if c in df_feat.columns])

    print(f"  Output: {len(df_feat):,} rows x {len(df_feat.columns)} cols")
    print(f"\nFeature columns:\n  {list(df_feat.columns)}")

    df_feat.to_csv(OUTPUT_CSV)
    print(f"\nSaved: {OUTPUT_CSV}  ({OUTPUT_CSV.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()