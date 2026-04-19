"""
03_exploratory_data_analysis.py
-------------------------------
Loads the consolidated telemetry dataset and produces a suite of
publication-quality plots saved to /screenshots/ for the paper.

Usage:
    python src/03_exploratory_data_analysis.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# -----------------------------------------------------------------------------
PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
SCREENSHOTS = Path(__file__).parent.parent / "screenshots"
CSV_INPUT = PROCESSED_DIR / "telemetry_consolidated.csv"
# -----------------------------------------------------------------------------

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 200
plt.rcParams["font.size"] = 10


def load_data():
    df = pd.read_csv(CSV_INPUT, parse_dates=["timestamp"], index_col="timestamp")
    print(f"Loaded {len(df):,} records from {df.index.min()} to {df.index.max()}")
    return df


def plot_daily_load_profile(df):
    hourly = df.groupby(["hour_of_day", "is_weekend"])["total_power_kw"].mean().unstack()
    hourly.columns = ["Weekday", "Weekend"]

    fig, ax = plt.subplots(figsize=(10, 5))
    hourly.plot(ax=ax, marker="o", linewidth=2)
    ax.set_title("Average Daily Load Profile - Weekday vs Weekend", fontweight="bold")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Mean Power (kW)")
    ax.set_xticks(range(0, 24, 2))
    ax.legend(title="")
    plt.tight_layout()
    out = SCREENSHOTS / "fig_daily_load_profile.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out.name}")


def plot_power_vs_outside_temp(df):
    fig, ax = plt.subplots(figsize=(9, 5))
    sample = df.sample(min(2000, len(df)), random_state=42)
    ax.scatter(sample["outside_temp_c"], sample["total_power_kw"],
               alpha=0.4, s=15, c=sample["occupancy"], cmap="viridis")
    ax.set_title("Total Power vs Outdoor Temperature (colored by occupancy)",
                 fontweight="bold")
    ax.set_xlabel("Outside Temperature (C)")
    ax.set_ylabel("Total Power (kW)")
    cbar = plt.colorbar(ax.collections[0], ax=ax)
    cbar.set_label("Occupancy")
    plt.tight_layout()
    out = SCREENSHOTS / "fig_power_vs_outside_temp.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out.name}")


def plot_device_contribution(df):
    device_cols = [c for c in df.columns if c.endswith("_kw") and c != "total_power_kw"
                   and c != "peak_threshold_kw"]
    means = df[device_cols].mean().sort_values(ascending=True)
    means.index = [c.replace("_kw", "").replace("_", " ").title() for c in means.index]

    fig, ax = plt.subplots(figsize=(8, 6))
    means.plot(kind="barh", ax=ax, color=sns.color_palette("viridis", len(means)))
    ax.set_title("Average Power Contribution by Device", fontweight="bold")
    ax.set_xlabel("Mean Power (kW)")
    plt.tight_layout()
    out = SCREENSHOTS / "fig_device_contribution.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out.name}")


def plot_time_series_sample(df):
    window = df.iloc[:576]
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

    axes[0].plot(window.index, window["total_power_kw"], color="#2E86AB", linewidth=1.2)
    axes[0].axhline(window["peak_threshold_kw"].iloc[0], color="red", linestyle="--",
                    alpha=0.6, label="Peak threshold")
    axes[0].set_ylabel("Total Power (kW)")
    axes[0].set_title("Sample Telemetry Window", fontweight="bold")
    axes[0].legend(loc="upper right")

    axes[1].plot(window.index, window["inside_temp_c"], color="#E63946", label="Indoor")
    axes[1].plot(window.index, window["outside_temp_c"], color="#457B9D", label="Outdoor")
    axes[1].set_ylabel("Temperature (C)")
    axes[1].legend(loc="upper right")

    axes[2].fill_between(window.index, window["occupancy"], alpha=0.4, color="#A8DADC",
                          step="mid")
    axes[2].plot(window.index, window["occupancy"], color="#1D3557", drawstyle="steps-mid")
    axes[2].set_ylabel("Occupancy")
    axes[2].set_xlabel("Time")

    plt.tight_layout()
    out = SCREENSHOTS / "fig_timeseries_sample.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out.name}")


def plot_correlation_heatmap(df):
    numeric_cols = ["total_power_kw", "outside_temp_c", "inside_temp_c",
                    "occupancy", "heater_state", "hour_of_day", "is_weekend",
                    "tariff_usd_per_kwh", "heater_kw", "fridge_kw", "laptops_kw"]
    numeric_cols = [c for c in numeric_cols if c in df.columns]
    corr = df[numeric_cols].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                vmin=-1, vmax=1, square=True, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Feature Correlation Matrix", fontweight="bold")
    plt.tight_layout()
    out = SCREENSHOTS / "fig_correlation_heatmap.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out.name}")


def summary_statistics(df):
    print("\n" + "=" * 60)
    print("KEY STATISTICS (for paper)")
    print("=" * 60)
    print(f"Total records:            {len(df):,}")
    print(f"Observation period:       {df.index.min()}  -->  {df.index.max()}")
    days = (df.index.max() - df.index.min()).total_seconds() / 86400
    print(f"Duration (days):          {days:.1f}")
    print(f"Mean power:               {df['total_power_kw'].mean():.3f} kW")
    print(f"Peak power:               {df['total_power_kw'].max():.3f} kW")
    print(f"Min power:                {df['total_power_kw'].min():.3f} kW")
    print(f"Mean outdoor temp:        {df['outside_temp_c'].mean():.2f} C")
    print(f"Min outdoor temp:         {df['outside_temp_c'].min():.2f} C")
    print(f"Peak threshold violations: {df['peak_violation'].sum()} "
          f"({df['peak_violation'].mean() * 100:.2f}%)")
    print(f"Avg cost per hour:        ${df['est_cost_usd_per_hour'].mean():.4f}")
    print(f"Daily cost estimate:      ${df['est_cost_usd_per_hour'].mean() * 24:.2f}")
    print("=" * 60)


def main():
    SCREENSHOTS.mkdir(parents=True, exist_ok=True)
    df = load_data()
    summary_statistics(df)

    print("\nGenerating plots...")
    plot_daily_load_profile(df)
    plot_power_vs_outside_temp(df)
    plot_device_contribution(df)
    plot_time_series_sample(df)
    plot_correlation_heatmap(df)
    print(f"\nAll plots saved to: {SCREENSHOTS}")


if __name__ == "__main__":
    main()