"""
Generate simulator-section visuals for the IEEE paper and notebook.

Outputs to /home/claude/iot-energy-project/screenshots/:
  - fig_simulator_architecture.png
  - fig_device_power_ranges.png
  - fig_telemetry_payload_schema.png
  - fig_weather_integration.png
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from pathlib import Path

SCREENSHOTS = Path(__file__).parent.parent / "screenshots"
SCREENSHOTS.mkdir(exist_ok=True)

# Consistent color palette
C_PRIMARY = "#1E2761"
C_ACCENT  = "#2E86AB"
C_SUCCESS = "#06A77D"
C_WARN    = "#F4A261"
C_DANGER  = "#E63946"
C_MUTED   = "#64748B"
C_BG      = "#F8FAFC"
C_BORDER  = "#E2E8F0"


# =============================================================================
# FIGURE 1: Simulator Architecture Diagram
# =============================================================================
def draw_simulator_architecture():
    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis("off")

    def draw_box(x, y, w, h, text, fc, tc="white", fontsize=10, bold=True):
        box = FancyBboxPatch((x, y), w, h,
                              boxstyle="round,pad=0.02,rounding_size=0.1",
                              linewidth=1.2, edgecolor=fc, facecolor=fc)
        ax.add_patch(box)
        ax.text(x + w/2, y + h/2, text, ha="center", va="center",
                color=tc, fontsize=fontsize,
                fontweight="bold" if bold else "normal")

    def draw_arrow(x1, y1, x2, y2, color="#64748B", style="-|>"):
        arrow = FancyArrowPatch((x1, y1), (x2, y2),
                                 arrowstyle=style, mutation_scale=14,
                                 color=color, linewidth=1.3)
        ax.add_patch(arrow)

    # Title
    ax.text(7, 7.6, "Smart-Home IoT Simulator Architecture",
            ha="center", fontsize=15, fontweight="bold", color=C_PRIMARY)

    # Top row: External inputs
    draw_box(0.3, 6.0, 2.6, 0.9, "Open-Meteo\nWeather API", C_WARN, fontsize=10)
    draw_box(3.5, 6.0, 2.2, 0.9, "Time & Date\n(datetime)", C_MUTED, fontsize=10)
    draw_box(6.3, 6.0, 2.2, 0.9, "Occupancy\nModel", C_MUTED, fontsize=10)
    draw_box(9.1, 6.0, 2.4, 0.9, "Config\n(config.py)", C_MUTED, fontsize=10)

    # Middle row: Simulator core
    draw_box(1.0, 3.8, 12.0, 1.6,
              "winter_simulator_v2.py  —  Main Simulation Loop",
              C_PRIMARY, fontsize=13)

    # Device model boxes
    devices_row = [
        ("Heater\n(hysteresis)", 0.4, 2.3, 1.6, 0.9, C_DANGER),
        ("Fridge\n(cycling)",    2.2, 2.3, 1.6, 0.9, C_ACCENT),
        ("Water Heater",         4.0, 2.3, 1.6, 0.9, C_ACCENT),
        ("Lights + Lamps",       5.8, 2.3, 1.6, 0.9, C_ACCENT),
        ("TV / PC / PS5",        7.6, 2.3, 1.6, 0.9, C_ACCENT),
        ("Kitchen events",       9.4, 2.3, 1.6, 0.9, C_ACCENT),
        ("Laundry cycles",      11.2, 2.3, 1.6, 0.9, C_ACCENT),
    ]
    for txt, x, y, w, h, fc in devices_row:
        draw_box(x, y, w, h, txt, fc, fontsize=8)

    # Sensor noise + aggregation
    draw_box(2.0, 0.9, 4.5, 0.85,
              "Sensor Noise  (±0.3°C, 3-7% power)", C_WARN, fontsize=10)
    draw_box(7.5, 0.9, 4.5, 0.85,
              "Aggregation + Cost Calc", C_SUCCESS, fontsize=10)

    # MQTT publish
    draw_box(4.5, 0.0, 5.0, 0.7, "MQTT Publish → AWS IoT Core",
              C_PRIMARY, fontsize=11)

    # Arrows
    # External → simulator
    for x in [1.6, 4.6, 7.4, 10.3]:
        draw_arrow(x, 6.0, x, 5.4)
    # Simulator → devices
    for _name, x, _, _, _, _ in devices_row:
        draw_arrow(x + 0.8, 3.8, x + 0.8, 3.2)
    # Devices → noise/agg
    draw_arrow(4.0, 2.3, 4.25, 1.75)
    draw_arrow(10.0, 2.3, 9.75, 1.75)
    # Noise/agg → MQTT
    draw_arrow(6.0, 0.9, 6.5, 0.7)
    draw_arrow(9.5, 0.9, 8.5, 0.7)

    plt.tight_layout()
    out = SCREENSHOTS / "fig_simulator_architecture.png"
    plt.savefig(out, bbox_inches="tight", dpi=180, facecolor="white")
    plt.close()
    print(f"  Saved: {out.name}")


# =============================================================================
# FIGURE 2: Device Power Ranges
# =============================================================================
def draw_device_power_ranges():
    # From config.py — in kW
    devices = [
        ("Heater",         2.5, 5.0, C_DANGER),
        ("Water Heater",   3.0, 4.5, C_DANGER),
        ("Dryer",          2.0, 3.5, C_WARN),
        ("Air Fryer",      1.2, 1.8, C_WARN),
        ("Microwave",      1.0, 1.5, C_WARN),
        ("Washer",         0.4, 0.8, C_ACCENT),
        ("PC",             0.30, 0.70, C_ACCENT),
        ("Lights",         0.05, 0.40, C_ACCENT),
        ("PS5",            0.18, 0.25, C_MUTED),
        ("Fridge",         0.08, 0.25, C_MUTED),
        ("TV",             0.08, 0.20, C_MUTED),
        ("Laptop (each)",  0.04, 0.10, C_MUTED),
        ("Table Lamps",    0.02, 0.06, C_MUTED),
        ("Chargers",       0.01, 0.05, C_MUTED),
    ]

    # Sort by max power descending for visual
    fig, ax = plt.subplots(figsize=(11, 6.5))

    names = [d[0] for d in devices]
    mins = [d[1] for d in devices]
    maxs = [d[2] for d in devices]
    colors = [d[3] for d in devices]

    y_pos = np.arange(len(devices))
    # Draw range bars
    for i, (lo, hi, c) in enumerate(zip(mins, maxs, colors)):
        ax.barh(i, hi - lo, left=lo, height=0.6, color=c, alpha=0.85,
                edgecolor="white", linewidth=1.5)
        # Label inside / beside bar
        midpoint = (lo + hi) / 2
        label = f"{lo}–{hi} kW" if hi < 1.0 else f"{lo:.1f}–{hi:.1f} kW"
        ax.text(hi + 0.08, i, label, va="center", fontsize=9, color="#1F2937")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("Rated Power Range (kW)", fontsize=11, fontweight="bold")
    ax.set_title("Simulated Device Power Ranges (14 appliances)",
                 fontsize=13, fontweight="bold", color=C_PRIMARY, pad=12)
    ax.set_xlim(0, 6.0)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    # Category legend
    cat_patches = [
        mpatches.Patch(color=C_DANGER, label="Heating (dominant load)"),
        mpatches.Patch(color=C_WARN,   label="Appliance events (kitchen/laundry)"),
        mpatches.Patch(color=C_ACCENT, label="Regular devices"),
        mpatches.Patch(color=C_MUTED,  label="Low-draw electronics"),
    ]
    ax.legend(handles=cat_patches, loc="lower right", fontsize=9,
              framealpha=0.9)

    plt.tight_layout()
    out = SCREENSHOTS / "fig_device_power_ranges.png"
    plt.savefig(out, bbox_inches="tight", dpi=180, facecolor="white")
    plt.close()
    print(f"  Saved: {out.name}")


# =============================================================================
# FIGURE 3: Sample Telemetry Payload Schema
# =============================================================================
def draw_telemetry_payload():
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    # Title
    ax.text(5, 9.5, "Sample MQTT Telemetry Payload",
            ha="center", fontsize=14, fontweight="bold", color=C_PRIMARY)
    ax.text(5, 9.15, "Published to topic  home/energy/telemetry  every 10 seconds",
            ha="center", fontsize=10, color=C_MUTED, style="italic")

    # Main JSON code block
    json_text = '''{
  "timestamp_iso":        "2026-02-15T18:23:10",
  "home_id":              "H1",
  "season":               "winter",
  "rooms":                ["LivingRoom", "Kitchen", "Bedroom1",
                           "Bedroom2", "Bedroom3", "Bathroom", "Balcony"],
  "occupancy":            3,

  "outside_temp_c":       -8.42,
  "inside_temp_c":        20.87,
  "setpoint_temp_c":      21.0,
  "heater_state":         1,

  "hour_of_day":          18,
  "is_weekend":           0,

  "tariff_usd_per_kwh":   0.25,
  "est_cost_usd_per_hour":1.0875,

  "total_power_kw":       4.35,
  "peak_threshold_kw":    6.5,
  "peak_violation":       0,

  "devices": {
      "heater_kw":        3.214,
      "fridge_kw":        0.112,
      "lights_kw":        0.295,
      "table_lamps_kw":   0.041,
      "water_heater_kw":  0.0,
      "tv_kw":            0.156,
      "laptops_kw":       0.087,
      "pc_kw":            0.0,
      "ps5_kw":           0.0,
      "chargers_kw":      0.032,
      "microwave_kw":     0.0,
      "air_fryer_kw":     0.0,
      "washer_kw":        0.0,
      "dryer_kw":         0.0
  },

  "laundry_state":        "IDLE"
}'''

    # Draw the code block with syntax highlighting
    box = FancyBboxPatch((0.5, 0.5), 9.0, 8.3,
                          boxstyle="round,pad=0.05,rounding_size=0.05",
                          linewidth=1.5, edgecolor=C_BORDER, facecolor="#F9FAFB")
    ax.add_patch(box)

    ax.text(0.75, 8.6, json_text, family="monospace", fontsize=8.5,
            va="top", color="#1F2937",
            transform=ax.transData)

    plt.tight_layout()
    out = SCREENSHOTS / "fig_telemetry_payload_schema.png"
    plt.savefig(out, bbox_inches="tight", dpi=180, facecolor="white")
    plt.close()
    print(f"  Saved: {out.name}")


# =============================================================================
# FIGURE 4: Weather API Integration Flow
# =============================================================================
def draw_weather_integration():
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6)
    ax.axis("off")

    def draw_box(x, y, w, h, text, fc, tc="white", fontsize=10, bold=True):
        box = FancyBboxPatch((x, y), w, h,
                              boxstyle="round,pad=0.02,rounding_size=0.1",
                              linewidth=1.2, edgecolor=fc, facecolor=fc)
        ax.add_patch(box)
        ax.text(x + w/2, y + h/2, text, ha="center", va="center",
                color=tc, fontsize=fontsize,
                fontweight="bold" if bold else "normal")

    def draw_arrow(x1, y1, x2, y2, text=None, color=C_MUTED):
        arrow = FancyArrowPatch((x1, y1), (x2, y2),
                                 arrowstyle="-|>", mutation_scale=14,
                                 color=color, linewidth=1.4)
        ax.add_patch(arrow)
        if text:
            ax.text((x1+x2)/2, (y1+y2)/2 + 0.2, text,
                    ha="center", fontsize=9, color=color, style="italic")

    # Title
    ax.text(7, 5.5, "Live Weather Integration (Open-Meteo API)",
            ha="center", fontsize=14, fontweight="bold", color=C_PRIMARY)

    # External API
    draw_box(0.5, 3.0, 2.8, 1.2, "Open-Meteo\nAPI\napi.open-meteo.com",
              C_WARN, fontsize=9)

    # Cache layer
    draw_box(4.8, 3.0, 3.2, 1.2,
              "LiveWeatherCache\n(15-minute TTL)",
              C_ACCENT, fontsize=10)

    # Simulator
    draw_box(9.5, 3.0, 3.8, 1.2,
              "winter_simulator_v2.py\nMain Loop (every 10s)",
              C_PRIMARY, fontsize=10)

    # Syracuse coordinates
    draw_box(0.5, 0.8, 2.8, 1.0,
              "Syracuse, NY\n(43.0481, -76.1474)", C_MUTED, fontsize=9)

    # Query flow
    draw_arrow(3.3, 3.6, 4.8, 3.6, "HTTP GET\ntemperature_2m")
    draw_arrow(8.0, 3.6, 9.5, 3.6, None)
    # Put the function label clearly above the arrow
    ax.text(8.75, 4.35, "get_outside_temp_c()", ha="center",
            fontsize=9, color=C_MUTED, style="italic")

    # Coordinates feed
    draw_arrow(1.9, 1.8, 1.9, 3.0)

    # Cache refresh label
    ax.text(2.4, 2.4, "lat/lon\nparams", fontsize=8, color=C_MUTED,
            ha="left", style="italic")

    # Fallback
    ax.text(6.4, 2.4, "⚠ Fallback: synthetic_winter_outside() if API fails",
            ha="center", fontsize=9, color=C_DANGER, style="italic")

    # Note box
    ax.text(7, 0.5,
            "Syracuse winter temps drive heater demand — realistic API data produces realistic heating loads.",
            ha="center", fontsize=9.5, color="#1F2937",
            style="italic",
            bbox=dict(boxstyle="round,pad=0.4", facecolor=C_BG,
                      edgecolor=C_BORDER, linewidth=1))

    plt.tight_layout()
    out = SCREENSHOTS / "fig_weather_integration.png"
    plt.savefig(out, bbox_inches="tight", dpi=180, facecolor="white")
    plt.close()
    print(f"  Saved: {out.name}")


# =============================================================================
if __name__ == "__main__":
    print("Generating simulator visuals...")
    draw_simulator_architecture()
    draw_device_power_ranges()
    draw_telemetry_payload()
    draw_weather_integration()
    print("\nAll simulator visuals saved to:", SCREENSHOTS)
