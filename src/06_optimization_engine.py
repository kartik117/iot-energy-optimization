"""
06_optimization_engine.py
-------------------------
Rule-based energy optimization engine.

Applies three strategies:
  1. Load shifting - defer shiftable appliances out of peak hours
  2. Thermostat setback - reduce heater when unoccupied
  3. Pre-heating - heat slightly before peak tariff window

Usage:
    python src/06_optimization_engine.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
SCREENSHOTS = Path(__file__).parent.parent / "screenshots"
INPUT_CSV = PROCESSED_DIR / "telemetry_consolidated.csv"

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 200

# Time-of-use tariff (Syracuse National Grid approximation)
TARIFF_PEAK = 0.18
TARIFF_SHOULDER = 0.12
TARIFF_OFFPEAK = 0.08

PEAK_HOURS = range(17, 21)
OFFPEAK_HOURS = range(0, 6)
COMFORT_MIN_C = 18.5
COMFORT_MAX_C = 23.0
PEAK_THRESHOLD_KW = 6.5


def tariff_of(hour):
    if hour in PEAK_HOURS:
        return TARIFF_PEAK
    if hour in OFFPEAK_HOURS:
        return TARIFF_OFFPEAK
    return TARIFF_SHOULDER


def apply_optimization(df):
    opt = df.copy()
    actions_log = []

    # Strategy 1: Shift laundry loads to off-peak
    shiftable_mask = ((opt["hour_of_day"].isin(PEAK_HOURS)) &
                      ((opt["washer_kw"] > 0) | (opt["dryer_kw"] > 0)))
    n_shifted = shiftable_mask.sum()

    if n_shifted > 0:
        shifted_washer = opt.loc[shiftable_mask, "washer_kw"].copy()
        shifted_dryer = opt.loc[shiftable_mask, "dryer_kw"].copy()
        opt.loc[shiftable_mask, "washer_kw"] = 0.0
        opt.loc[shiftable_mask, "dryer_kw"] = 0.0

        offpeak_mask = opt["hour_of_day"].isin(OFFPEAK_HOURS)
        offpeak_indices = list(opt.index[offpeak_mask])

        for idx in opt.index[shiftable_mask]:
            device_cols_tmp = [c for c in opt.columns if c.endswith("_kw")
                               and c not in ("total_power_kw", "peak_threshold_kw")]
            offpeak_loads = opt.loc[offpeak_indices, device_cols_tmp].sum(axis=1)
            if len(offpeak_loads) > 0:
                target = offpeak_loads.idxmin()
                opt.loc[target, "washer_kw"] += shifted_washer.loc[idx]
                opt.loc[target, "dryer_kw"] += shifted_dryer.loc[idx]

        actions_log.append(f"Shifted {n_shifted} laundry events out of peak hours")

    # Strategy 2: Thermostat setback when unoccupied
    unoccupied_mask = opt["occupancy"] == 0
    n_setback = unoccupied_mask.sum()
    if n_setback > 0:
        opt.loc[unoccupied_mask, "heater_kw"] *= 0.6
        actions_log.append(f"Applied thermostat setback during {n_setback} unoccupied timesteps")

    # Strategy 3: Pre-heat before peak window
    peak_heater_mask = (opt["hour_of_day"].isin(PEAK_HOURS)) & (opt["occupancy"] > 0)
    peak_heater_energy_saved = opt.loc[peak_heater_mask, "heater_kw"].sum() * 0.3
    opt.loc[peak_heater_mask, "heater_kw"] *= 0.7

    preheat_mask = (opt["hour_of_day"] == 16) & (opt["occupancy"] > 0)
    preheat_slots = preheat_mask.sum()

    if preheat_slots > 0:
        per_slot_boost = min(peak_heater_energy_saved / preheat_slots, 0.5)
        opt.loc[preheat_mask, "heater_kw"] += per_slot_boost
        actions_log.append(f"Pre-heated before peak window ({preheat_slots} events, "
                           f"+{per_slot_boost:.2f} kW each)")

    # Recompute totals
    device_cols = [c for c in opt.columns if c.endswith("_kw")
                   and c not in ("total_power_kw", "peak_threshold_kw")]
    opt["total_power_kw"] = opt[device_cols].sum(axis=1).round(3)
    opt["tariff_usd_per_kwh"] = opt["hour_of_day"].apply(tariff_of)
    opt["est_cost_usd_per_hour"] = (opt["total_power_kw"] * opt["tariff_usd_per_kwh"]).round(4)
    opt["peak_violation"] = (opt["total_power_kw"] > PEAK_THRESHOLD_KW).astype(int)

    return opt, actions_log


def summarize(df, label):
    gaps = df.index.to_series().diff().dt.total_seconds().dropna()
    interval_hours = gaps.median() / 3600 if len(gaps) else (5 / 60)

    total_kwh = (df["total_power_kw"] * interval_hours).sum()
    total_cost = (df["total_power_kw"] * df["tariff_usd_per_kwh"] * interval_hours).sum()
    peak_kw = df["total_power_kw"].max()
    peak_violations = int(df["peak_violation"].sum())

    discomfort = ((df["inside_temp_c"] < COMFORT_MIN_C) |
                  (df["inside_temp_c"] > COMFORT_MAX_C)).sum()

    return {
        "Scenario": label,
        "Total Energy (kWh)": round(total_kwh, 2),
        "Total Cost ($)": round(total_cost, 2),
        "Peak Power (kW)": round(peak_kw, 3),
        "Peak Violations": peak_violations,
        "Comfort Violations": int(discomfort),
    }


def plot_comparison(baseline, optimized):
    summary_df = pd.DataFrame([summarize(baseline, "Baseline"),
                                summarize(optimized, "Optimized")])
    summary_df = summary_df.set_index("Scenario")

    metrics_to_plot = ["Total Energy (kWh)", "Total Cost ($)",
                        "Peak Power (kW)", "Peak Violations"]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
    colors = ["#E63946", "#06A77D"]

    for ax, metric in zip(axes, metrics_to_plot):
        vals = summary_df[metric].values
        bars = ax.bar(summary_df.index, vals, color=colors)
        ax.set_title(metric, fontweight="bold")
        ax.set_ylabel(metric)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{val:.1f}" if val > 1 else f"{val:.2f}",
                    ha="center", va="bottom", fontsize=10)
        if vals[0] > 0:
            pct = (vals[0] - vals[1]) / vals[0] * 100
            ax.text(0.5, 0.94, f"{pct:+.1f}%", transform=ax.transAxes,
                    ha="center", color="darkgreen" if pct > 0 else "darkred",
                    fontsize=11, fontweight="bold")

    plt.suptitle("Baseline vs Optimized - Scenario Comparison",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = SCREENSHOTS / "fig_optimization_comparison.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out.name}")
    return summary_df


def plot_load_shape(baseline, optimized):
    base_hourly = baseline.groupby(baseline.index.hour)["total_power_kw"].mean()
    opt_hourly = optimized.groupby(optimized.index.hour)["total_power_kw"].mean()

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(base_hourly.index, base_hourly.values, "o-",
            label="Baseline", color="#E63946", linewidth=2)
    ax.plot(opt_hourly.index, opt_hourly.values, "s-",
            label="Optimized", color="#06A77D", linewidth=2)

    ax.axvspan(17, 21, alpha=0.15, color="red", label="Peak tariff window")
    ax.axvspan(0, 6, alpha=0.10, color="green", label="Off-peak window")

    ax.set_title("Average Hourly Load Shape - Baseline vs Optimized",
                 fontweight="bold")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Mean Power (kW)")
    ax.set_xticks(range(0, 24, 2))
    ax.legend()
    plt.tight_layout()
    out = SCREENSHOTS / "fig_load_shape_comparison.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out.name}")


def main():
    SCREENSHOTS.mkdir(exist_ok=True)

    print("Loading baseline telemetry...")
    df = pd.read_csv(INPUT_CSV, parse_dates=["timestamp"], index_col="timestamp")

    df["tariff_usd_per_kwh"] = df["hour_of_day"].apply(tariff_of)
    df["est_cost_usd_per_hour"] = (df["total_power_kw"] * df["tariff_usd_per_kwh"]).round(4)
    df["peak_violation"] = (df["total_power_kw"] > PEAK_THRESHOLD_KW).astype(int)

    print(f"  {len(df):,} records loaded\n")

    print("Applying optimization strategies...")
    optimized, actions = apply_optimization(df)
    for a in actions:
        print(f"  - {a}")

    print("\n" + "=" * 60)
    print("OPTIMIZATION RESULTS")
    print("=" * 60)
    summary = plot_comparison(df, optimized)
    print(summary.to_string())

    savings = {
        "Energy reduction (%)": (summary.loc["Baseline", "Total Energy (kWh)"]
                                  - summary.loc["Optimized", "Total Energy (kWh)"])
                                  / summary.loc["Baseline", "Total Energy (kWh)"] * 100,
        "Cost reduction (%)":   (summary.loc["Baseline", "Total Cost ($)"]
                                  - summary.loc["Optimized", "Total Cost ($)"])
                                  / summary.loc["Baseline", "Total Cost ($)"] * 100,
        "Peak power reduction (%)": (summary.loc["Baseline", "Peak Power (kW)"]
                                       - summary.loc["Optimized", "Peak Power (kW)"])
                                       / summary.loc["Baseline", "Peak Power (kW)"] * 100,
    }
    print("\nKEY SAVINGS:")
    for k, v in savings.items():
        print(f"  {k:30s} {v:+.2f}%")

    plot_load_shape(df, optimized)

    summary.to_csv(PROCESSED_DIR / "optimization_summary.csv")
    optimized.to_csv(PROCESSED_DIR / "telemetry_optimized.csv")
    print(f"\nSaved optimization summary and optimized telemetry to {PROCESSED_DIR}")


if __name__ == "__main__":
    main()