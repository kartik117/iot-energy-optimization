"""
08_rl_optimization_engine.py
----------------------------
Reinforcement Learning-based energy optimization using Q-learning.

The RL agent learns an optimal control policy by interacting with a
simulation environment built from the historical telemetry data.

STATE (discretized):
  - hour_bucket (peak / shoulder / offpeak)
  - occupancy_bucket (empty / low / medium / high)
  - temp_delta_bucket (below / at / above setpoint)
  - laundry_queued (0 / 1)
  - predicted_demand_bucket (low / medium / high)

ACTIONS (5 discrete):
  0: do_nothing
  1: shift_laundry_to_offpeak
  2: thermostat_setback
  3: preheat_now
  4: aggressive_combined (shift + setback)

REWARD:
  + cost_savings_vs_baseline (USD)
  + peak_reduction_bonus (if peak_violation avoided)
  - comfort_penalty (if temp outside 18.5-23 C)

Usage:
    python src/08_rl_optimization_engine.py
"""

import sys
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import defaultdict

warnings.filterwarnings("ignore")

# -----------------------------------------------------------------------------
PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
MODELS_DIR = Path(__file__).parent.parent / "models"
SCREENSHOTS = Path(__file__).parent.parent / "screenshots"
INPUT_CSV = PROCESSED_DIR / "telemetry_consolidated.csv"

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 200

# -----------------------------------------------------------------------------
# ENVIRONMENT CONFIG (must match script 06 for fair comparison)
# -----------------------------------------------------------------------------
TARIFF_PEAK = 0.18
TARIFF_SHOULDER = 0.12
TARIFF_OFFPEAK = 0.08
PEAK_HOURS = range(17, 21)
OFFPEAK_HOURS = range(0, 6)
COMFORT_MIN_C = 18.5
COMFORT_MAX_C = 23.0
PEAK_THRESHOLD_KW = 6.5

# RL HYPERPARAMETERS
N_EPISODES = 500
LEARNING_RATE = 0.15        # alpha
DISCOUNT_FACTOR = 0.95      # gamma
INITIAL_EPSILON = 1.0       # exploration start
FINAL_EPSILON = 0.05        # exploration end
EPSILON_DECAY = 0.995

N_ACTIONS = 5
ACTION_NAMES = [
    "do_nothing",
    "shift_laundry",
    "thermostat_setback",
    "preheat",
    "aggressive_combined",
]
# -----------------------------------------------------------------------------


def tariff_of(hour):
    if hour in PEAK_HOURS:
        return TARIFF_PEAK
    if hour in OFFPEAK_HOURS:
        return TARIFF_OFFPEAK
    return TARIFF_SHOULDER


def discretize_state(row, laundry_queued):
    """Convert continuous observation into a discrete state tuple for Q-table."""
    hour = int(row["hour_of_day"])
    if hour in PEAK_HOURS:
        hour_b = 2
    elif hour in OFFPEAK_HOURS:
        hour_b = 0
    else:
        hour_b = 1

    occ = int(row["occupancy"])
    if occ == 0:
        occ_b = 0
    elif occ == 1:
        occ_b = 1
    elif occ <= 2:
        occ_b = 2
    else:
        occ_b = 3

    inside_t = float(row["inside_temp_c"])
    setpoint = float(row["setpoint_temp_c"])
    delta = inside_t - setpoint
    if delta < -0.5:
        temp_b = 0   # too cold
    elif delta > 0.5:
        temp_b = 2   # too warm
    else:
        temp_b = 1   # at setpoint

    power = float(row["total_power_kw"])
    if power < 1.0:
        demand_b = 0
    elif power < 3.0:
        demand_b = 1
    else:
        demand_b = 2

    return (hour_b, occ_b, temp_b, int(laundry_queued), demand_b)


def apply_action(row, action, laundry_queued):
    """Applies action to row and returns (modified_power_kw, new_heater_kw,
       new_laundry_queued, action_effects)."""
    hour = int(row["hour_of_day"])
    is_peak = hour in PEAK_HOURS
    is_offpeak = hour in OFFPEAK_HOURS
    is_preheat_window = hour == 16
    occ = int(row["occupancy"])

    heater_kw = float(row["heater_kw"])
    washer_kw = float(row["washer_kw"])
    dryer_kw = float(row["dryer_kw"])

    laundry_running = (washer_kw > 0 or dryer_kw > 0)

    if action == 0:
        # do_nothing - keep baseline
        pass

    elif action == 1:
        # shift_laundry: if running during peak, defer
        if is_peak and laundry_running:
            washer_kw = 0.0
            dryer_kw = 0.0
            laundry_queued = 1
        elif is_offpeak and laundry_queued:
            # run queued laundry now
            washer_kw += 0.5
            dryer_kw += 1.5
            laundry_queued = 0

    elif action == 2:
        # thermostat_setback: reduce heater by 40% if unoccupied
        if occ == 0:
            heater_kw *= 0.6

    elif action == 3:
        # preheat: in preheat window, add modest heating to reduce peak heating later
        if is_preheat_window and occ > 0:
            heater_kw += 0.5
        elif is_peak and occ > 0:
            # Less heating needed because of earlier preheat
            heater_kw *= 0.7

    elif action == 4:
        # aggressive_combined: shift laundry + setback + reduced peak heat
        if is_peak and laundry_running:
            washer_kw = 0.0
            dryer_kw = 0.0
            laundry_queued = 1
        elif is_offpeak and laundry_queued:
            washer_kw += 0.5
            dryer_kw += 1.5
            laundry_queued = 0
        if occ == 0:
            heater_kw *= 0.6
        if is_peak and occ > 0:
            heater_kw *= 0.7

    # Recompute total power with modified devices
    other_devices = sum(
        float(row[c]) for c in row.index
        if c.endswith("_kw")
        and c not in ("total_power_kw", "peak_threshold_kw",
                       "heater_kw", "washer_kw", "dryer_kw")
    )
    total = heater_kw + washer_kw + dryer_kw + other_devices

    return total, heater_kw, washer_kw, dryer_kw, laundry_queued


def compute_reward(baseline_cost, new_cost, new_total_power, inside_temp):
    """Reward = cost savings + peak avoidance bonus - comfort penalty."""
    cost_savings = baseline_cost - new_cost
    peak_bonus = 0.05 if new_total_power <= PEAK_THRESHOLD_KW else -0.10
    comfort_penalty = 0.0
    if inside_temp < COMFORT_MIN_C:
        comfort_penalty = -0.5 * (COMFORT_MIN_C - inside_temp)
    elif inside_temp > COMFORT_MAX_C:
        comfort_penalty = -0.5 * (inside_temp - COMFORT_MAX_C)

    return cost_savings + peak_bonus + comfort_penalty


def run_episode(df, q_table, epsilon, train=True):
    """Run one pass through the dataset as an episode. Returns stats."""
    laundry_queued = 0
    total_reward = 0.0
    total_cost_optimized = 0.0
    total_cost_baseline = 0.0
    action_counts = defaultdict(int)
    peak_violations = 0

    interval_hours = 1.0 / 60  # approximate, just for cost accumulation

    # Iterate through the telemetry as a sequence
    for i in range(len(df) - 1):
        row = df.iloc[i]
        next_row = df.iloc[i + 1]

        state = discretize_state(row, laundry_queued)

        # Epsilon-greedy action selection
        if train and np.random.random() < epsilon:
            action = np.random.randint(N_ACTIONS)
        else:
            q_values = q_table[state]
            action = int(np.argmax(q_values))

        # Apply action and simulate outcome
        new_total_kw, new_heater, new_washer, new_dryer, laundry_queued = \
            apply_action(row, action, laundry_queued)

        hour = int(row["hour_of_day"])
        tariff = tariff_of(hour)
        baseline_cost = float(row["total_power_kw"]) * tariff * interval_hours
        new_cost = new_total_kw * tariff * interval_hours

        reward = compute_reward(baseline_cost, new_cost, new_total_kw,
                                 float(row["inside_temp_c"]))

        total_reward += reward
        total_cost_baseline += baseline_cost
        total_cost_optimized += new_cost
        action_counts[action] += 1
        if new_total_kw > PEAK_THRESHOLD_KW:
            peak_violations += 1

        # Q-learning update
        if train:
            next_state = discretize_state(next_row, laundry_queued)
            best_next_q = np.max(q_table[next_state])
            td_target = reward + DISCOUNT_FACTOR * best_next_q
            td_error = td_target - q_table[state][action]
            q_table[state][action] += LEARNING_RATE * td_error

    return {
        "total_reward": total_reward,
        "baseline_cost": total_cost_baseline,
        "optimized_cost": total_cost_optimized,
        "cost_reduction_pct": (total_cost_baseline - total_cost_optimized)
                              / total_cost_baseline * 100 if total_cost_baseline > 0 else 0,
        "peak_violations": peak_violations,
        "action_counts": dict(action_counts),
    }


def train_agent(df):
    """Train Q-learning agent across N_EPISODES."""
    print("\n" + "=" * 60)
    print("TRAINING Q-LEARNING AGENT")
    print("=" * 60)
    print(f"Episodes: {N_EPISODES}")
    print(f"Learning rate (alpha): {LEARNING_RATE}")
    print(f"Discount factor (gamma): {DISCOUNT_FACTOR}")
    print(f"Epsilon: {INITIAL_EPSILON} -> {FINAL_EPSILON}")
    print(f"Actions: {ACTION_NAMES}")

    q_table = defaultdict(lambda: np.zeros(N_ACTIONS))
    epsilon = INITIAL_EPSILON

    rewards_history = []
    cost_reduction_history = []
    epsilon_history = []

    for ep in range(N_EPISODES):
        stats = run_episode(df, q_table, epsilon, train=True)
        rewards_history.append(stats["total_reward"])
        cost_reduction_history.append(stats["cost_reduction_pct"])
        epsilon_history.append(epsilon)

        # Decay epsilon
        epsilon = max(FINAL_EPSILON, epsilon * EPSILON_DECAY)

        if (ep + 1) % 50 == 0:
            avg_reward = np.mean(rewards_history[-50:])
            avg_cost_red = np.mean(cost_reduction_history[-50:])
            print(f"  Ep {ep+1:4d}/{N_EPISODES}  "
                  f"reward={avg_reward:7.2f}  "
                  f"cost_red={avg_cost_red:5.2f}%  "
                  f"eps={epsilon:.3f}  "
                  f"|Q|={len(q_table)} states")

    print(f"\nTraining complete. Q-table size: {len(q_table)} unique states visited")
    return q_table, rewards_history, cost_reduction_history, epsilon_history


def plot_training_curves(rewards, cost_reductions, epsilons, fname):
    """Plot the agent's learning progress."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    # Smooth rewards with rolling mean
    rewards_smooth = pd.Series(rewards).rolling(20, min_periods=1).mean()
    axes[0].plot(rewards, alpha=0.3, color="#2E86AB", label="Episode reward")
    axes[0].plot(rewards_smooth, color="#2E86AB", linewidth=2, label="20-ep moving avg")
    axes[0].set_title("RL Training: Total Reward per Episode", fontweight="bold")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Total Reward")
    axes[0].legend()

    cost_smooth = pd.Series(cost_reductions).rolling(20, min_periods=1).mean()
    axes[1].plot(cost_reductions, alpha=0.3, color="#06A77D")
    axes[1].plot(cost_smooth, color="#06A77D", linewidth=2)
    axes[1].axhline(10.25, color="red", linestyle="--",
                     label="Rule-based optimizer (10.25%)")
    axes[1].set_title("RL Training: Cost Reduction %", fontweight="bold")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Cost Reduction (%)")
    axes[1].legend()

    axes[2].plot(epsilons, color="#E63946", linewidth=2)
    axes[2].set_title("Epsilon Decay (Exploration -> Exploitation)",
                       fontweight="bold")
    axes[2].set_xlabel("Episode")
    axes[2].set_ylabel("Epsilon")

    plt.tight_layout()
    out = SCREENSHOTS / fname
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out.name}")


def plot_three_way_comparison(baseline_stats, rl_stats, rule_based_summary_path,
                                fname):
    """Compare baseline vs rule-based (from 06) vs RL agent."""
    # Load rule-based results
    if rule_based_summary_path.exists():
        rb_summary = pd.read_csv(rule_based_summary_path, index_col="Scenario")
        rb_cost = rb_summary.loc["Optimized", "Total Cost ($)"]
        rb_baseline_cost = rb_summary.loc["Baseline", "Total Cost ($)"]
        rb_reduction_pct = (rb_baseline_cost - rb_cost) / rb_baseline_cost * 100
        rb_peak = rb_summary.loc["Optimized", "Peak Power (kW)"]
        rb_peak_violations = int(rb_summary.loc["Optimized", "Peak Violations"])
    else:
        rb_reduction_pct = 0
        rb_peak_violations = 0

    # Build comparison data
    scenarios = ["Baseline", "Rule-Based\n(Script 06)", "RL Agent\n(Q-Learning)"]
    cost_reductions = [0, rb_reduction_pct, rl_stats["cost_reduction_pct"]]
    peak_violations = [baseline_stats["peak_violations"], rb_peak_violations,
                       rl_stats["peak_violations"]]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = ["#E63946", "#F4A261", "#06A77D"]

    # Cost reduction bars
    bars = axes[0].bar(scenarios, cost_reductions, color=colors)
    axes[0].set_title("Cost Reduction Comparison", fontweight="bold")
    axes[0].set_ylabel("Cost Reduction (%)")
    axes[0].axhline(0, color="black", linewidth=0.5)
    for bar, val in zip(bars, cost_reductions):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                      f"{val:+.2f}%", ha="center", va="bottom",
                      fontsize=11, fontweight="bold")

    # Peak violations
    bars = axes[1].bar(scenarios, peak_violations, color=colors)
    axes[1].set_title("Peak Threshold Violations", fontweight="bold")
    axes[1].set_ylabel("Number of Violations")
    for bar, val in zip(bars, peak_violations):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                      f"{int(val)}", ha="center", va="bottom",
                      fontsize=11, fontweight="bold")

    plt.suptitle("Three-Way Strategy Comparison: Baseline vs Rule-Based vs RL",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = SCREENSHOTS / fname
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out.name}")


def plot_action_distribution(action_counts, fname):
    """Bar chart of how often the trained agent picked each action."""
    fig, ax = plt.subplots(figsize=(10, 5))
    counts = [action_counts.get(i, 0) for i in range(N_ACTIONS)]
    total = sum(counts)
    percentages = [100 * c / total if total > 0 else 0 for c in counts]

    colors = sns.color_palette("viridis", N_ACTIONS)
    bars = ax.bar(ACTION_NAMES, percentages, color=colors)
    ax.set_title("RL Agent: Action Distribution on Trained Policy",
                  fontweight="bold")
    ax.set_ylabel("Usage (%)")
    ax.set_xticklabels(ACTION_NAMES, rotation=15, ha="right")
    for bar, pct, count in zip(bars, percentages, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f"{pct:.1f}%\n(n={count})", ha="center", va="bottom",
                 fontsize=9)
    plt.tight_layout()
    out = SCREENSHOTS / fname
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out.name}")


def save_rl_summary(baseline_stats, rl_stats, rule_based_reduction_pct):
    """Save a summary CSV that the dashboard / paper can reference."""
    summary = pd.DataFrame([
        {"Strategy": "Baseline", "Cost Reduction (%)": 0.0,
         "Peak Violations": baseline_stats["peak_violations"]},
        {"Strategy": "Rule-Based Optimizer",
         "Cost Reduction (%)": rule_based_reduction_pct,
         "Peak Violations": "see script 06"},
        {"Strategy": "RL Agent (Q-Learning)",
         "Cost Reduction (%)": rl_stats["cost_reduction_pct"],
         "Peak Violations": rl_stats["peak_violations"]},
    ])
    summary.to_csv(PROCESSED_DIR / "rl_optimization_summary.csv", index=False)
    print(f"\nSaved: {PROCESSED_DIR / 'rl_optimization_summary.csv'}")
    print(summary.to_string(index=False))


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    SCREENSHOTS.mkdir(exist_ok=True)

    print("Loading telemetry...")
    df = pd.read_csv(INPUT_CSV, parse_dates=["timestamp"], index_col="timestamp")
    df = df.sort_index()
    print(f"  {len(df):,} records loaded")

    # Establish baseline (do-nothing policy)
    baseline_q = defaultdict(lambda: np.zeros(N_ACTIONS))
    baseline_stats = run_episode(df, baseline_q, epsilon=0.0, train=False)
    print(f"\nBaseline (do-nothing) peak violations: {baseline_stats['peak_violations']}")

    # Train the RL agent
    q_table, rewards, cost_reductions, epsilons = train_agent(df)

    # Evaluate trained agent (epsilon=0 => pure exploitation)
    print("\n" + "=" * 60)
    print("EVALUATING TRAINED RL AGENT")
    print("=" * 60)
    final_stats = run_episode(df, q_table, epsilon=0.0, train=False)
    print(f"  Cost reduction:    {final_stats['cost_reduction_pct']:.2f}%")
    print(f"  Peak violations:   {final_stats['peak_violations']}  "
          f"(baseline: {baseline_stats['peak_violations']})")
    print(f"  Action usage:")
    total_actions = sum(final_stats["action_counts"].values())
    for i, name in enumerate(ACTION_NAMES):
        count = final_stats["action_counts"].get(i, 0)
        pct = 100 * count / total_actions if total_actions else 0
        print(f"    {name:25s}  {pct:5.1f}%  (n={count})")

    # Load rule-based result for comparison
    rb_summary_path = PROCESSED_DIR / "optimization_summary.csv"
    if rb_summary_path.exists():
        rb = pd.read_csv(rb_summary_path, index_col="Scenario")
        rb_reduction = (rb.loc["Baseline", "Total Cost ($)"]
                        - rb.loc["Optimized", "Total Cost ($)"]) \
                       / rb.loc["Baseline", "Total Cost ($)"] * 100
        print(f"\n  Rule-based optimizer (script 06): {rb_reduction:.2f}% cost reduction")
        print(f"  RL agent result:                  {final_stats['cost_reduction_pct']:.2f}% cost reduction")
        if final_stats["cost_reduction_pct"] > rb_reduction:
            print(f"  --> RL agent OUTPERFORMS rule-based by "
                  f"{final_stats['cost_reduction_pct'] - rb_reduction:.2f} percentage points")
        else:
            print(f"  --> Rule-based outperforms RL by "
                  f"{rb_reduction - final_stats['cost_reduction_pct']:.2f} percentage points")
    else:
        rb_reduction = 0

    # Plots
    print("\nGenerating plots...")
    plot_training_curves(rewards, cost_reductions, epsilons,
                          "fig_rl_training_curves.png")
    plot_three_way_comparison(baseline_stats, final_stats, rb_summary_path,
                                "fig_three_way_comparison.png")
    plot_action_distribution(final_stats["action_counts"],
                              "fig_rl_action_distribution.png")

    # Save Q-table
    q_table_dict = dict(q_table)
    with open(MODELS_DIR / "q_table.pkl", "wb") as f:
        pickle.dump({
            "q_table": q_table_dict,
            "n_states": len(q_table_dict),
            "action_names": ACTION_NAMES,
            "hyperparameters": {
                "episodes": N_EPISODES,
                "alpha": LEARNING_RATE,
                "gamma": DISCOUNT_FACTOR,
                "epsilon_decay": EPSILON_DECAY,
            },
        }, f)
    print(f"\nQ-table saved: {MODELS_DIR / 'q_table.pkl'}")

    # Summary CSV for dashboard / paper
    save_rl_summary(baseline_stats, final_stats, rb_reduction)

    print("\n" + "=" * 60)
    print("RL TRAINING COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
