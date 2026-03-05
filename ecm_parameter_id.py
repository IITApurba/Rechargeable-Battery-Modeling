"""
ecm_parameter_id.py  –  1RC ECM Parameter Identification (Time-Varying)
=========================================================================
Identifies the time-varying Equivalent Circuit Model parameters
(R₀, Rₚ, Cₚ) from the BoL discharge cycle using sliding-window
least-squares optimisation (scipy.optimize.curve_fit).

Model:  V_terminal = OCV(SOC) − I·R₀ − Vₚ
        dVₚ/dt     = I/Cₚ − Vₚ/(Rₚ·Cₚ)

Approach:
  1. Estimate R₀ from the mean (OCV − V_terminal) / I  offset,
     then fix R₀ and fit Rₚ, Cₚ for the residual dynamics.
  2. Optionally refine all three jointly.
  3. Repeat in sliding windows to capture SOC-dependence.

Inputs:
    bol_discharge_cycle.csv   – cleaned discharge data
    ocv_soc_table.csv         – 101-point OCV-SOC lookup table

Outputs:
    ecm_parameters.json       – identified parameters (global + per-window)
    ecm_parameters.png        – diagnostic plots

Dependencies: numpy, pandas, scipy, matplotlib, json
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit, minimize
from scipy.interpolate import interp1d

# ═══════════════════════════════════════════════════
# 1.  CONFIGURATION
# ═══════════════════════════════════════════════════
BASE_DIR = os.path.dirname(__file__)
DISCHARGE_CSV = os.path.join(BASE_DIR, "bol_discharge_cycle.csv")
OCV_TABLE_CSV = os.path.join(BASE_DIR, "ocv_soc_table.csv")
OUTPUT_JSON   = os.path.join(BASE_DIR, "ecm_parameters.json")
OUTPUT_PNG    = os.path.join(BASE_DIR, "ecm_parameters.png")

# Sliding window settings
N_WINDOWS     = 20
WINDOW_OVERLAP = 0.25

print("=" * 70)
print("  1RC ECM Parameter Identification  –  battery01 BoL Discharge")
print("=" * 70)

# ═══════════════════════════════════════════════════
# 2.  LOAD DATA
# ═══════════════════════════════════════════════════
print("\n── Loading data ──")
df = pd.read_csv(DISCHARGE_CSV)
print(f"  Discharge samples : {len(df)}")

time_s  = df["cycle_time_s"].values
voltage = df["voltage_load"].values
current = df["current_load"].values
temp_c  = df["temperature_battery"].values

# Load OCV-SOC lookup table
lut = pd.read_csv(OCV_TABLE_CSV)
soc_lut = lut["SOC"].values
ocv_lut = lut["OCV_V"].values
print(f"  OCV-SOC LUT       : {len(soc_lut)} points, "
      f"OCV range [{ocv_lut.min():.3f}, {ocv_lut.max():.3f}] V")

ocv_interp = interp1d(soc_lut, ocv_lut, kind="linear",
                       fill_value="extrapolate")

# ═══════════════════════════════════════════════════
# 3.  COULOMB COUNTING — True SOC
# ═══════════════════════════════════════════════════
print("\n── Coulomb counting ──")
dt_arr = np.diff(time_s)
avg_current = 0.5 * (current[:-1] + current[1:])
Q_extracted_As = np.sum(avg_current * dt_arr)
Q_nom_Ah = Q_extracted_As / 3600.0

soc = np.ones(len(time_s))
for k in range(1, len(time_s)):
    delta_q = 0.5 * (current[k - 1] + current[k]) * (time_s[k] - time_s[k - 1])
    soc[k] = soc[k - 1] - delta_q / Q_extracted_As

print(f"  Q_extracted  : {Q_nom_Ah:.4f} Ah")
print(f"  SOC range    : {soc[-1]:.4f} → {soc[0]:.4f}")

# OCV at every time step
ocv_at_t = ocv_interp(soc)

# ═══════════════════════════════════════════════════
# 4.  1RC ECM FORWARD MODEL
# ═══════════════════════════════════════════════════
def ecm_1rc_simulate(time_arr, current_arr, ocv_arr, R0, Rp, Cp):
    """
    Simulate the 1RC ECM terminal voltage using Forward-Euler.

    V_terminal = OCV(SOC) − I·R₀ − Vₚ
    dVₚ/dt     = I/Cₚ − Vₚ/(Rₚ·Cₚ)
    """
    n = len(time_arr)
    Vp = np.zeros(n)
    tau = max(Rp * Cp, 1e-6)

    for k in range(1, n):
        dt_k = time_arr[k] - time_arr[k - 1]
        if dt_k <= 0:
            Vp[k] = Vp[k - 1]
            continue
        dVp = (current_arr[k - 1] / max(Cp, 1e-6) - Vp[k - 1] / tau) * dt_k
        Vp[k] = Vp[k - 1] + dVp

    V_term = ocv_arr - current_arr * R0 - Vp
    return V_term


# ═══════════════════════════════════════════════════
# 5.  TWO-STAGE FITTING
# ═══════════════════════════════════════════════════
def fit_ecm_window(t_win, I_win, V_win, ocv_win):
    """
    Two-stage ECM fit for a data window:
      Stage 1: Estimate R₀ from the mean overpotential.
      Stage 2: Fit Rₚ, Cₚ (and refine R₀) via curve_fit.
    """
    # Stage 1: Quick R₀ estimate from median overpotential
    I_mean = np.mean(np.abs(I_win))
    if I_mean < 0.01:
        I_mean = 0.01
    overpotential = ocv_win - V_win           # = I·R₀ + Vₚ
    R0_est = float(np.median(overpotential) / I_mean)
    R0_est = max(R0_est, 0.001)               # at least 1 mΩ

    # Stage 2: Fit all three parameters with curve_fit
    t0 = t_win[0]
    t_shifted = t_win - t0

    def model(x_dummy, R0, Rp, Cp):
        return ecm_1rc_simulate(t_shifted, I_win, ocv_win, R0, Rp, Cp)

    # Initial guess: R₀ from stage 1, Rₚ ~20% of R₀, Cₚ ~500 F
    p0 = [R0_est, max(R0_est * 0.2, 0.005), 500.0]

    bounds = ([0.001, 0.001, 5.0],
              [1.0,   1.0,   50000.0])

    try:
        popt, pcov = curve_fit(
            model,
            xdata=np.arange(len(t_shifted)),
            ydata=V_win,
            p0=p0,
            bounds=bounds,
            maxfev=15000,
            ftol=1e-12,
            xtol=1e-12,
        )
        V_pred = ecm_1rc_simulate(t_shifted, I_win, ocv_win, *popt)
        rmse = np.sqrt(np.mean((V_win - V_pred) ** 2))
        return tuple(popt), rmse, V_pred
    except RuntimeError as e:
        print(f"    ⚠ curve_fit failed: {e}")
        V_pred = ecm_1rc_simulate(t_shifted, I_win, ocv_win, *p0)
        rmse = np.sqrt(np.mean((V_win - V_pred) ** 2))
        return tuple(p0), rmse, V_pred


# ═══════════════════════════════════════════════════
# 6.  GLOBAL FIT (full discharge)
# ═══════════════════════════════════════════════════
print("\n── Global 1RC fit (full discharge) ──")

popt_global, rmse_global, V_pred_global = fit_ecm_window(
    time_s, current, voltage, ocv_at_t,
)
R0_g, Rp_g, Cp_g = popt_global
tau_g = Rp_g * Cp_g

print(f"  R₀  = {R0_g * 1000:.3f} mΩ")
print(f"  Rₚ  = {Rp_g * 1000:.3f} mΩ")
print(f"  Cₚ  = {Cp_g:.2f} F")
print(f"  τ   = {tau_g:.2f} s")
print(f"  RMSE = {rmse_global * 1000:.2f} mV")

# ═══════════════════════════════════════════════════
# 7.  SLIDING-WINDOW FIT
# ═══════════════════════════════════════════════════
print(f"\n── Sliding-window fit ({N_WINDOWS} windows, "
      f"{WINDOW_OVERLAP * 100:.0f}% overlap) ──")

n_samples = len(time_s)
base_window_size = int(n_samples / (N_WINDOWS * (1 - WINDOW_OVERLAP) + WINDOW_OVERLAP))
step_size = int(base_window_size * (1 - WINDOW_OVERLAP))

window_results = []

for w in range(N_WINDOWS):
    i_start = w * step_size
    i_end = min(i_start + base_window_size, n_samples)
    if i_start >= n_samples:
        break

    t_win = time_s[i_start:i_end]
    I_win = current[i_start:i_end]
    V_win = voltage[i_start:i_end]
    ocv_win = ocv_at_t[i_start:i_end]
    soc_win = soc[i_start:i_end]

    if len(t_win) < 20:
        continue

    popt, rmse, V_pred = fit_ecm_window(t_win, I_win, V_win, ocv_win)

    R0_w, Rp_w, Cp_w = popt
    tau_w = Rp_w * Cp_w
    soc_mid = float(np.mean(soc_win))
    soc_start = float(soc_win[0])
    soc_end = float(soc_win[-1])

    window_results.append({
        "window": w + 1,
        "index_start": int(i_start),
        "index_end": int(i_end),
        "time_start_s": round(float(t_win[0]), 3),
        "time_end_s": round(float(t_win[-1]), 3),
        "soc_start": round(soc_start, 4),
        "soc_end": round(soc_end, 4),
        "soc_mid": round(soc_mid, 4),
        "R0_ohm": round(float(R0_w), 6),
        "Rp_ohm": round(float(Rp_w), 6),
        "Cp_F": round(float(Cp_w), 2),
        "tau_s": round(float(tau_w), 2),
        "rmse_V": round(float(rmse), 6),
    })

    print(f"  Window {w + 1:2d}  SOC [{soc_start:.2f}→{soc_end:.2f}]  "
          f"R₀={R0_w*1000:.2f}mΩ  Rₚ={Rp_w*1000:.2f}mΩ  "
          f"Cₚ={Cp_w:.0f}F  τ={tau_w:.1f}s  RMSE={rmse*1000:.1f}mV")

print(f"\n  Total windows fitted: {len(window_results)}")

# ═══════════════════════════════════════════════════
# 8.  SAVE JSON OUTPUT
# ═══════════════════════════════════════════════════
print("\n── Saving ecm_parameters.json ──")

output_data = {
    "metadata": {
        "battery_id": "battery01",
        "dataset": "NASA Randomized Battery Usage Dataset",
        "cycle": "BoL full discharge",
        "model_type": "1RC (Thevenin)",
        "method": "scipy.optimize.curve_fit (bounded least-squares, two-stage)",
        "n_samples": int(n_samples),
        "discharge_duration_s": round(float(time_s[-1]), 3),
        "Q_nom_Ah": round(Q_nom_Ah, 4),
        "n_windows": len(window_results),
        "window_overlap_pct": WINDOW_OVERLAP * 100,
    },
    "global_fit": {
        "R0_ohm": round(float(R0_g), 6),
        "Rp_ohm": round(float(Rp_g), 6),
        "Cp_F": round(float(Cp_g), 2),
        "tau_s": round(float(tau_g), 2),
        "rmse_V": round(float(rmse_global), 6),
    },
    "windowed_fits": window_results,
}

with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(output_data, f, indent=2, ensure_ascii=False)
print(f"  Saved → {OUTPUT_JSON}")

# ═══════════════════════════════════════════════════
# 9.  DIAGNOSTIC PLOTS
# ═══════════════════════════════════════════════════
print("\n── Generating plots ──")

soc_mids  = [r["soc_mid"] for r in window_results]
R0_vals   = [r["R0_ohm"] for r in window_results]
Rp_vals   = [r["Rp_ohm"] for r in window_results]
Cp_vals   = [r["Cp_F"]   for r in window_results]
tau_vals  = [r["tau_s"]   for r in window_results]
rmse_vals = [r["rmse_V"] * 1000 for r in window_results]  # mV

fig, axes = plt.subplots(3, 2, figsize=(14, 12))
fig.suptitle("1RC ECM Parameter Identification  –  battery01 BoL",
             fontsize=14, fontweight="bold")

# (a) Voltage fit — global
ax = axes[0, 0]
ax.plot(time_s / 60, voltage, color="#1f77b4", linewidth=1.0,
        label="Measured", alpha=0.8)
ax.plot(time_s / 60, V_pred_global, color="#ff7f0e", linewidth=1.2,
        linestyle="--", label=f"1RC fit (RMSE={rmse_global*1000:.1f} mV)")
ax.set_xlabel("Time (min)")
ax.set_ylabel("Voltage (V)")
ax.set_title("(a) Global Voltage Fit")
ax.legend(fontsize=9)
ax.grid(True, linestyle="--", alpha=0.4)

# (b) R₀ vs SOC
ax = axes[0, 1]
ax.plot(np.array(soc_mids) * 100, np.array(R0_vals) * 1000,
        "o-", color="#d62728", markersize=5, linewidth=1.5)
ax.axhline(R0_g * 1000, color="#d62728", linestyle=":", alpha=0.5,
           label=f"Global R₀ = {R0_g*1000:.1f} mΩ")
ax.set_xlabel("SOC (%)")
ax.set_ylabel("R₀ (mΩ)")
ax.set_title("(b) Ohmic Resistance R₀ vs SOC")
ax.legend(fontsize=9)
ax.grid(True, linestyle="--", alpha=0.4)
ax.invert_xaxis()

# (c) Rₚ vs SOC
ax = axes[1, 0]
ax.plot(np.array(soc_mids) * 100, np.array(Rp_vals) * 1000,
        "s-", color="#2ca02c", markersize=5, linewidth=1.5)
ax.axhline(Rp_g * 1000, color="#2ca02c", linestyle=":", alpha=0.5,
           label=f"Global Rₚ = {Rp_g*1000:.1f} mΩ")
ax.set_xlabel("SOC (%)")
ax.set_ylabel("Rₚ (mΩ)")
ax.set_title("(c) Polarisation Resistance Rₚ vs SOC")
ax.legend(fontsize=9)
ax.grid(True, linestyle="--", alpha=0.4)
ax.invert_xaxis()

# (d) Cₚ vs SOC
ax = axes[1, 1]
ax.plot(np.array(soc_mids) * 100, Cp_vals,
        "^-", color="#9467bd", markersize=5, linewidth=1.5)
ax.axhline(Cp_g, color="#9467bd", linestyle=":", alpha=0.5,
           label=f"Global Cₚ = {Cp_g:.0f} F")
ax.set_xlabel("SOC (%)")
ax.set_ylabel("Cₚ (F)")
ax.set_title("(d) Polarisation Capacitance Cₚ vs SOC")
ax.legend(fontsize=9)
ax.grid(True, linestyle="--", alpha=0.4)
ax.invert_xaxis()

# (e) τ = Rₚ·Cₚ vs SOC
ax = axes[2, 0]
ax.plot(np.array(soc_mids) * 100, tau_vals,
        "D-", color="#8c564b", markersize=5, linewidth=1.5)
ax.axhline(tau_g, color="#8c564b", linestyle=":", alpha=0.5,
           label=f"Global τ = {tau_g:.1f} s")
ax.set_xlabel("SOC (%)")
ax.set_ylabel("τ (s)")
ax.set_title("(e) Time Constant τ = Rₚ·Cₚ vs SOC")
ax.legend(fontsize=9)
ax.grid(True, linestyle="--", alpha=0.4)
ax.invert_xaxis()

# (f) Per-window RMSE
ax = axes[2, 1]
ax.bar(np.array(soc_mids) * 100, rmse_vals,
       width=3.5, color="#17becf", edgecolor="k", alpha=0.8)
ax.axhline(rmse_global * 1000, color="red", linestyle="--", alpha=0.7,
           label=f"Global RMSE = {rmse_global*1000:.1f} mV")
ax.set_xlabel("SOC (%)")
ax.set_ylabel("RMSE (mV)")
ax.set_title("(f) Per-Window Fit RMSE")
ax.legend(fontsize=9)
ax.grid(True, linestyle="--", alpha=0.4)
ax.invert_xaxis()

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(OUTPUT_PNG, dpi=150)
print(f"  Plot saved → {OUTPUT_PNG}")
plt.show()

# ═══════════════════════════════════════════════════
# 10.  SUMMARY
# ═══════════════════════════════════════════════════
print("\n" + "=" * 70)
print("  PARAMETER IDENTIFICATION SUMMARY")
print("=" * 70)
print(f"\n  Model        : 1RC Thevenin ECM")
print(f"  Data         : battery01 BoL discharge ({n_samples} samples)")
print(f"  Method       : Two-stage bounded least-squares (curve_fit)")
print(f"\n  ┌─ Global Fit ──────────────────────────────────┐")
print(f"  │  R₀ = {R0_g*1000:8.3f} mΩ                      │")
print(f"  │  Rₚ = {Rp_g*1000:8.3f} mΩ                      │")
print(f"  │  Cₚ = {Cp_g:8.1f}  F                       │")
print(f"  │  τ  = {tau_g:8.2f}  s                       │")
print(f"  │  RMSE = {rmse_global*1000:6.2f} mV                      │")
print(f"  └─────────────────────────────────────────────────┘")
print(f"\n  Windowed fits : {len(window_results)} windows")

if window_results:
    R0_arr = np.array(R0_vals) * 1000
    Rp_arr = np.array(Rp_vals) * 1000
    print(f"    R₀ range   : {R0_arr.min():.3f} – {R0_arr.max():.3f} mΩ")
    print(f"    Rₚ range   : {Rp_arr.min():.3f} – {Rp_arr.max():.3f} mΩ")
    print(f"    Cₚ range   : {min(Cp_vals):.0f} – {max(Cp_vals):.0f} F")
    print(f"    τ  range   : {min(tau_vals):.1f} – {max(tau_vals):.1f} s")
    print(f"    RMSE range : {min(rmse_vals):.1f} – {max(rmse_vals):.1f} mV")

print(f"\n  Outputs:")
print(f"    → {OUTPUT_JSON}")
print(f"    → {OUTPUT_PNG}")
print("\n✓ ECM parameter identification complete.")
