"""
data_cleaning.py  -  NASA Randomized Battery Dataset  -  Data Cleaning & BoL Discharge Visualization
=============================================================================================================
Loads battery01.csv, parses timestamps, isolates the first full discharge cycle at
Beginning-of-Life (BoL), prints summary statistics, and plots Voltage / Current /
Temperature vs. Time for data-quality verification.

Dependencies: pandas, numpy, matplotlib
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ──────────────────────────────────────────────
# 1.  CONFIGURATION
# ──────────────────────────────────────────────
CSV_PATH = os.path.join(
    os.path.dirname(__file__),
    "battery_alt_dataset", "battery_alt_dataset",
    "regular_alt_batteries", "battery01.csv",
)
OUTPUT_PNG = os.path.join(os.path.dirname(__file__), "bol_discharge_cycle.png")

# ──────────────────────────────────────────────
# 2.  LOAD & PARSE
# ──────────────────────────────────────────────
print("Loading CSV …")
df = pd.read_csv(CSV_PATH)
print(f"  Raw shape: {df.shape}")

# Parse start_time as datetime and compute absolute timestamp
df["start_time"] = pd.to_datetime(df["start_time"])
df["absolute_time"] = df["start_time"] + pd.to_timedelta(df["time"], unit="s")

# ──────────────────────────────────────────────
# 3.  DROP NaN SENSOR ROWS
# ──────────────────────────────────────────────
# Idle/rest rows (mode == 0) often have NaN for voltage_load and current_load.
# We keep them but note the count.  For analysis / plotting we will filter by mode.
nan_load = df["voltage_load"].isna().sum()
print(f"  Rows with NaN voltage_load: {nan_load}")

# ──────────────────────────────────────────────
# 4.  FILTER BoL SESSION (first start_time)
# ──────────────────────────────────────────────
first_session = df["start_time"].min()
bol = df[df["start_time"] == first_session].copy()
print(f"\n  BoL session start_time : {first_session}")
print(f"  BoL rows              : {len(bol)}")
print(f"  Mode distribution     :")
for mode_val, count in bol["mode"].value_counts().sort_index().items():
    label = {-1: "Discharge", 0: "Rest/Idle", 1: "Charge"}.get(int(mode_val), str(mode_val))
    print(f"      mode {mode_val:+.0f}  ({label:>10s}) : {count}")

# ──────────────────────────────────────────────
# 5.  ISOLATE FIRST FULL DISCHARGE CYCLE
# ──────────────────────────────────────────────
# Tag contiguous blocks of constant mode
bol["mode_block"] = (bol["mode"] != bol["mode"].shift()).cumsum()
discharge_blocks = bol[bol["mode"] == -1.0]["mode_block"].unique()

if len(discharge_blocks) == 0:
    raise RuntimeError("No discharge segments found in the BoL session!")

first_block_id = discharge_blocks[0]
cycle = bol[bol["mode_block"] == first_block_id].copy()

# Normalise time within cycle to start from 0 s
cycle["cycle_time_s"] = cycle["time"] - cycle["time"].iloc[0]
cycle["cycle_time_min"] = cycle["cycle_time_s"] / 60.0

print(f"\n── First Full Discharge Cycle ──")
print(f"  Data points   : {len(cycle)}")
print(f"  Duration      : {cycle['cycle_time_s'].iloc[-1]:.1f} s  "
      f"({cycle['cycle_time_min'].iloc[-1]:.1f} min)")
print(f"  Voltage (V)   : {cycle['voltage_load'].min():.3f} – "
      f"{cycle['voltage_load'].max():.3f} V")
print(f"  Current (A)   : {cycle['current_load'].min():.3f} – "
      f"{cycle['current_load'].max():.3f} A")
print(f"  Mean Current  : {cycle['current_load'].mean():.3f} A")
print(f"  Temp (°C)     : {cycle['temperature_battery'].min():.2f} – "
      f"{cycle['temperature_battery'].max():.2f} °C")

# ──────────────────────────────────────────────
# 6.  EXPORT CLEANED CYCLE (optional CSV)
# ──────────────────────────────────────────────
cleaned_csv = os.path.join(os.path.dirname(__file__), "bol_discharge_cycle.csv")
cycle.to_csv(cleaned_csv, index=False)
print(f"\n  Cleaned discharge cycle saved → {cleaned_csv}")

# ──────────────────────────────────────────────
# 7.  PLOT
# ──────────────────────────────────────────────
fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
fig.suptitle("BoL First Discharge Cycle  –  battery01", fontsize=14, fontweight="bold")

t = cycle["cycle_time_min"].values  # x-axis in minutes

# --- Voltage ---
ax = axes[0]
ax.plot(t, cycle["voltage_load"].values, color="#1f77b4", linewidth=1.2)
ax.set_ylabel("Voltage (V)", fontsize=11)
ax.set_title("Terminal Voltage", fontsize=11)
ax.grid(True, linestyle="--", alpha=0.5)
ax.xaxis.set_major_locator(ticker.AutoLocator())

# --- Current ---
ax = axes[1]
ax.plot(t, cycle["current_load"].values, color="#d62728", linewidth=1.2)
ax.set_ylabel("Current (A)", fontsize=11)
ax.set_title("Load Current", fontsize=11)
ax.grid(True, linestyle="--", alpha=0.5)

# --- Temperature ---
ax = axes[2]
ax.plot(t, cycle["temperature_battery"].values, color="#2ca02c", linewidth=1.2)
ax.set_ylabel("Temperature (°C)", fontsize=11)
ax.set_title("Battery Temperature", fontsize=11)
ax.set_xlabel("Time (min)", fontsize=11)
ax.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(OUTPUT_PNG, dpi=150)
print(f"  Plot saved             → {OUTPUT_PNG}")
plt.show()
print("\nDone.")
