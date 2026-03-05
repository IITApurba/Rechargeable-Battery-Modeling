"""
soc_estimator_observer.py  –  Real-Time SOC Estimator (Luenberger Observer)
============================================================================
Estimates the State of Charge (SOC) of a Li-ion battery in real time using
a Luenberger Observer built on a 1RC Equivalent Circuit Model (ECM).

Observer law:
    SOC_corr = SOC_pred + K · (V_meas − V_pred)

where SOC_pred comes from Coulomb counting and V_pred from the 1RC ECM.

Inputs:
    ecm_parameters.json   – identified ECM parameters (global + windowed)
    ocv_soc_table.csv     – 101-point OCV-SOC lookup table
    bol_discharge_cycle.csv – measured cycle data (demo / validation)

Outputs:
    soc_observer_results.png – diagnostic plots
    Console metrics (RMSE, MAE for SOC and voltage)

────────────────────────────────────────────────────────────────────────────
DEPLOYMENT INSTRUCTIONS
────────────────────────────────────────────────────────────────────────────
1. Dependencies:
       pip install numpy pandas scipy matplotlib

2. Run:
       python soc_estimator_observer.py

3. For real-time / embedded deployment:
       • Replace the CSV data loading in the main block with a live sensor
         feed (e.g., CAN bus reader, serial port, or MQTT subscriber).
       • Call  luenberger_step()  once per sample with the latest current
         and voltage readings.  The function is stateless aside from the
         two carry-over variables (soc, Vp) which you maintain externally.
       • Typical sample rates: 1–10 Hz; adjust K accordingly.

4. Tuning the observer gain K:
       • K ≈ 0.01  → conservative, smooth tracking (default)
       • K ≈ 0.05  → faster correction, slightly noisier
       • K ≈ 0.001 → very slow correction, almost pure Coulomb counting
       Use a higher K when you trust the voltage measurement more than
       the current sensor, and vice versa.
────────────────────────────────────────────────────────────────────────────

Dependencies: numpy, pandas, scipy, matplotlib, json
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

# ═══════════════════════════════════════════════════════════════════
# 1.  CONFIGURATION
# ═══════════════════════════════════════════════════════════════════
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ECM_JSON      = os.path.join(BASE_DIR, "ecm_parameters.json")
OCV_TABLE_CSV = os.path.join(BASE_DIR, "ocv_soc_table.csv")
DISCHARGE_CSV = os.path.join(BASE_DIR, "bol_discharge_cycle.csv")
OUTPUT_PNG    = os.path.join(BASE_DIR, "soc_observer_results.png")

# Default observer gain  (V⁻¹)  —  see docstring for tuning guidance
DEFAULT_K = 0.01

# ═══════════════════════════════════════════════════════════════════
# 2.  LOAD EXTERNAL DATA
# ═══════════════════════════════════════════════════════════════════

def load_ecm_parameters(path: str) -> dict:
    """Load identified ECM parameters from JSON."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def load_ocv_table(path: str):
    """
    Load the OCV-SOC lookup table and return an interpolation function.

    Returns
    -------
    ocv_func : callable
        ocv_func(soc) → OCV in volts   (soc in [0, 1])
    """
    lut = pd.read_csv(path)
    soc_arr = lut["SOC"].values
    ocv_arr = lut["OCV_V"].values
    return interp1d(soc_arr, ocv_arr, kind="linear",
                    fill_value="extrapolate")

# ═══════════════════════════════════════════════════════════════════
# 3.  OCV LOOKUP  (thin wrapper for clarity)
# ═══════════════════════════════════════════════════════════════════

# Module-level OCV interpolator (initialised in main)
_ocv_interp = None

def ocv_from_soc(soc: float) -> float:
    """Return Open-Circuit Voltage for a given SOC ∈ [0, 1]."""
    return float(_ocv_interp(np.clip(soc, 0.0, 1.0)))

# ═══════════════════════════════════════════════════════════════════
# 4.  SOC-ADAPTIVE ECM PARAMETERS
# ═══════════════════════════════════════════════════════════════════

def get_ecm_params(soc: float, windowed_fits: list) -> tuple:
    """
    Select the best (R0, Rp, Cp) for the current SOC by finding the
    windowed fit whose midpoint SOC is closest to the query SOC.

    Parameters
    ----------
    soc : float
        Current state of charge ∈ [0, 1].
    windowed_fits : list[dict]
        The 'windowed_fits' list from ecm_parameters.json.

    Returns
    -------
    (R0, Rp, Cp) : tuple of float
    """
    best = None
    best_dist = float("inf")
    for w in windowed_fits:
        d = abs(w["soc_mid"] - soc)
        if d < best_dist:
            best_dist = d
            best = w
    return best["R0_ohm"], best["Rp_ohm"], best["Cp_F"]

# ═══════════════════════════════════════════════════════════════════
# 5.  ECM VOLTAGE PREDICTION
# ═══════════════════════════════════════════════════════════════════

def ecm_predict_voltage(soc: float, Vp: float, I: float,
                        R0: float) -> float:
    """
    Predict terminal voltage from the 1RC ECM:
        V_pred = OCV(SOC) − I·R₀ − Vₚ

    Parameters
    ----------
    soc : float   – current SOC
    Vp  : float   – polarisation voltage across RC pair (volts)
    I   : float   – load current (A, positive = discharge)
    R0  : float   – ohmic resistance (Ω)
    """
    return ocv_from_soc(soc) - I * R0 - Vp

# ═══════════════════════════════════════════════════════════════════
# 6.  LUENBERGER OBSERVER — SINGLE STEP
# ═══════════════════════════════════════════════════════════════════

def luenberger_step(soc_prev: float, Vp_prev: float,
                    I_k: float, V_meas: float, dt: float,
                    Q_nom_As: float, windowed_fits: list,
                    K: float = DEFAULT_K) -> tuple:
    """
    Execute one step of the Luenberger Observer.

    1. Coulomb-counting prediction:
           SOC_pred = SOC_prev − (I · dt) / Q_nom_As
    2. RC-state update (Forward Euler):
           Vp_new = Vp + (I/Cp − Vp/(Rp·Cp)) · dt
    3. Voltage prediction:
           V_pred = OCV(SOC_pred) − I·R₀ − Vp_new
    4. SOC correction:
           SOC_corr = SOC_pred + K · (V_meas − V_pred)

    Parameters
    ----------
    soc_prev     : previous corrected SOC
    Vp_prev      : previous polarisation voltage (V)
    I_k          : current at this step (A, positive = discharge)
    V_meas       : measured terminal voltage (V)
    dt           : time step (s)
    Q_nom_As     : nominal capacity in amp-seconds
    windowed_fits: windowed ECM fit list
    K            : observer gain (V⁻¹)

    Returns
    -------
    soc_corr : corrected SOC
    Vp_new   : updated polarisation voltage
    V_pred   : predicted terminal voltage (before correction)
    """
    # --- Step 1: Coulomb counting ---
    soc_pred = soc_prev - (I_k * dt) / Q_nom_As

    # --- Look up SOC-adaptive ECM parameters ---
    R0, Rp, Cp = get_ecm_params(soc_pred, windowed_fits)
    tau = max(Rp * Cp, 1e-6)

    # --- Step 2: RC state update (Forward Euler) ---
    dVp = (I_k / max(Cp, 1e-6) - Vp_prev / tau) * dt
    Vp_new = Vp_prev + dVp

    # --- Step 3: Predict terminal voltage ---
    V_pred = ecm_predict_voltage(soc_pred, Vp_new, I_k, R0)

    # --- Step 4: Luenberger correction ---
    soc_corr = soc_pred + K * (V_meas - V_pred)

    # Clamp SOC to physical bounds
    soc_corr = np.clip(soc_corr, 0.0, 1.0)

    return float(soc_corr), float(Vp_new), float(V_pred)

# ═══════════════════════════════════════════════════════════════════
# 7.  RUN OBSERVER OVER A FULL CYCLE
# ═══════════════════════════════════════════════════════════════════

def run_observer(time_s: np.ndarray, current: np.ndarray,
                 voltage: np.ndarray, Q_nom_As: float,
                 windowed_fits: list, soc0: float = 1.0,
                 K: float = DEFAULT_K) -> dict:
    """
    Run the Luenberger Observer over a complete discharge cycle.

    Parameters
    ----------
    time_s   : 1-D array of timestamps (seconds from cycle start)
    current  : 1-D array of load current (A)
    voltage  : 1-D array of measured terminal voltage (V)
    Q_nom_As : nominal capacity in amp-seconds
    windowed_fits : windowed ECM fit list from JSON
    soc0     : initial SOC (default 1.0 = fully charged)
    K        : observer gain

    Returns
    -------
    dict with keys:
        soc_est      – observer SOC estimates
        soc_coulomb  – pure Coulomb-counting SOC (ground truth)
        V_pred       – predicted terminal voltage
        V_meas       – measured terminal voltage (pass-through)
        time_s       – timestamps (pass-through)
    """
    n = len(time_s)
    soc_est     = np.zeros(n)
    soc_coulomb = np.zeros(n)
    V_pred_arr  = np.zeros(n)

    # Initialise
    soc_est[0]     = soc0
    soc_coulomb[0] = soc0
    V_pred_arr[0]  = voltage[0]
    Vp = 0.0  # initial polarisation voltage

    for k in range(1, n):
        dt = time_s[k] - time_s[k - 1]
        if dt <= 0:
            soc_est[k]     = soc_est[k - 1]
            soc_coulomb[k] = soc_coulomb[k - 1]
            V_pred_arr[k]  = V_pred_arr[k - 1]
            continue

        # Average current over interval (trapezoidal)
        I_avg = 0.5 * (current[k - 1] + current[k])

        # Coulomb counting ground truth
        soc_coulomb[k] = soc_coulomb[k - 1] - (I_avg * dt) / Q_nom_As

        # Observer step
        soc_est[k], Vp, V_pred_arr[k] = luenberger_step(
            soc_prev=soc_est[k - 1],
            Vp_prev=Vp,
            I_k=I_avg,
            V_meas=voltage[k],
            dt=dt,
            Q_nom_As=Q_nom_As,
            windowed_fits=windowed_fits,
            K=K,
        )

    return {
        "soc_est":     soc_est,
        "soc_coulomb": soc_coulomb,
        "V_pred":      V_pred_arr,
        "V_meas":      voltage,
        "time_s":      time_s,
    }

# ═══════════════════════════════════════════════════════════════════
# 8.  SIMULATE ON A NEW CYCLE (utility for alternate data)
# ═══════════════════════════════════════════════════════════════════

def simulate_new_cycle(csv_path: str, ecm_params: dict,
                       K: float = DEFAULT_K,
                       max_samples: int = 10000) -> dict:
    """
    Load a discharge segment from a raw battery CSV and run the observer.

    This is intended for validating on unseen data. The function isolates
    the first continuous discharge block (mode == -1) from the CSV.

    Parameters
    ----------
    csv_path    : path to a raw battery CSV (e.g. battery01.csv)
    ecm_params  : loaded ECM parameter dict
    K           : observer gain
    max_samples : cap on samples to keep memory in check

    Returns
    -------
    dict – same structure as run_observer output
    """
    df = pd.read_csv(csv_path, nrows=max_samples)

    # Filter to discharge rows (mode == -1)
    mask = df["mode"] == -1.0
    df_dis = df.loc[mask].copy()
    if len(df_dis) == 0:
        raise ValueError("No discharge data found in the provided CSV.")

    # Build relative time
    t0 = df_dis["time"].values[0]
    time_s  = df_dis["time"].values - t0
    voltage = df_dis["voltage_load"].values
    current = df_dis["current_load"].values

    Q_nom_As = ecm_params["metadata"]["Q_nom_Ah"] * 3600.0

    return run_observer(
        time_s=time_s,
        current=current,
        voltage=voltage,
        Q_nom_As=Q_nom_As,
        windowed_fits=ecm_params["windowed_fits"],
        soc0=1.0,
        K=K,
    )

# ═══════════════════════════════════════════════════════════════════
# 9.  METRICS & PLOTTING
# ═══════════════════════════════════════════════════════════════════

def compute_metrics(results: dict) -> dict:
    """Compute RMSE and MAE for SOC and voltage."""
    soc_err = results["soc_est"] - results["soc_coulomb"]
    v_err   = results["V_pred"] - results["V_meas"]

    return {
        "soc_rmse": float(np.sqrt(np.mean(soc_err ** 2))),
        "soc_mae":  float(np.mean(np.abs(soc_err))),
        "v_rmse":   float(np.sqrt(np.mean(v_err ** 2))),
        "v_mae":    float(np.mean(np.abs(v_err))),
    }


def plot_results(results: dict, metrics: dict, save_path: str):
    """Generate a 3-panel diagnostic plot."""
    t_min = results["time_s"] / 60.0

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    fig.suptitle("Luenberger Observer  –  Real-Time SOC Estimation",
                 fontsize=14, fontweight="bold")

    # ── (a) SOC ──
    ax = axes[0]
    ax.plot(t_min, results["soc_coulomb"] * 100, color="#1f77b4",
            linewidth=1.5, label="Coulomb Counting (ground truth)")
    ax.plot(t_min, results["soc_est"] * 100, color="#ff7f0e",
            linewidth=1.5, linestyle="--",
            label=f"Observer (RMSE={metrics['soc_rmse']*100:.2f}%)")
    ax.set_ylabel("SOC (%)")
    ax.set_title("(a)  State of Charge")
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.4)

    # ── (b) Voltage ──
    ax = axes[1]
    ax.plot(t_min, results["V_meas"], color="#1f77b4",
            linewidth=1.0, label="V measured", alpha=0.8)
    ax.plot(t_min, results["V_pred"], color="#ff7f0e",
            linewidth=1.2, linestyle="--",
            label=f"V predicted (RMSE={metrics['v_rmse']*1000:.1f} mV)")
    ax.set_ylabel("Voltage (V)")
    ax.set_title("(b)  Terminal Voltage")
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.4)

    # ── (c) SOC Error ──
    ax = axes[2]
    soc_err_pct = (results["soc_est"] - results["soc_coulomb"]) * 100
    ax.plot(t_min, soc_err_pct, color="#d62728", linewidth=1.0)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.axhline(5, color="gray", linewidth=0.8, linestyle=":",
               label="±5% target")
    ax.axhline(-5, color="gray", linewidth=0.8, linestyle=":")
    ax.fill_between(t_min, -5, 5, color="green", alpha=0.07)
    ax.set_ylabel("SOC Error (%)")
    ax.set_xlabel("Time (min)")
    ax.set_title("(c)  SOC Estimation Error")
    ax.legend(fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(save_path, dpi=150)
    print(f"  Plot saved → {save_path}")
    plt.show()


# ═══════════════════════════════════════════════════════════════════
# 10.  MAIN — DEMO RUN ON BoL DISCHARGE CYCLE
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 70)
    print("  Luenberger Observer  –  Real-Time SOC Estimator")
    print("=" * 70)

    # ── Load data ──
    print("\n── Loading data ──")
    ecm_params = load_ecm_parameters(ECM_JSON)
    _ocv_interp = load_ocv_table(OCV_TABLE_CSV)

    Q_nom_Ah = ecm_params["metadata"]["Q_nom_Ah"]
    Q_nom_As = Q_nom_Ah * 3600.0
    windowed_fits = ecm_params["windowed_fits"]
    print(f"  ECM parameters : {len(windowed_fits)} windowed fits loaded")
    print(f"  Q_nom          : {Q_nom_Ah:.4f} Ah  ({Q_nom_As:.1f} As)")

    # ── Load discharge cycle ──
    print("\n── Loading BoL discharge cycle ──")
    df = pd.read_csv(DISCHARGE_CSV)
    time_s  = df["cycle_time_s"].values
    voltage = df["voltage_load"].values
    current = df["current_load"].values
    print(f"  Samples        : {len(df)}")
    print(f"  Duration       : {time_s[-1]:.1f} s  ({time_s[-1]/60:.1f} min)")

    # ── Run observer ──
    print(f"\n── Running Luenberger Observer (K = {DEFAULT_K}) ──")
    results = run_observer(
        time_s=time_s,
        current=current,
        voltage=voltage,
        Q_nom_As=Q_nom_As,
        windowed_fits=windowed_fits,
        soc0=1.0,
        K=DEFAULT_K,
    )

    # ── Metrics ──
    metrics = compute_metrics(results)

    print("\n── Results ──")
    print(f"  SOC RMSE   : {metrics['soc_rmse'] * 100:.3f} %")
    print(f"  SOC MAE    : {metrics['soc_mae']  * 100:.3f} %")
    print(f"  Volt RMSE  : {metrics['v_rmse']   * 1000:.2f} mV")
    print(f"  Volt MAE   : {metrics['v_mae']    * 1000:.2f} mV")

    target_met = metrics["soc_rmse"] < 0.05
    print(f"\n  {'✓' if target_met else '✗'}  SOC RMSE {'<' if target_met else '≥'} 5% target"
          f"  →  {'PASS' if target_met else 'FAIL'}")

    # ── Plot ──
    print("\n── Generating diagnostic plots ──")
    plot_results(results, metrics, OUTPUT_PNG)

    # ── Summary ──
    print("\n" + "=" * 70)
    print("  SUMMARY")
    print("=" * 70)
    print(f"  Observer type  : Luenberger (1RC ECM, SOC-adaptive params)")
    print(f"  Gain K         : {DEFAULT_K}")
    print(f"  Cycle duration : {time_s[-1]/60:.1f} min  ({len(df)} samples)")
    print(f"  SOC range      : {results['soc_est'][-1]*100:.1f}% → "
          f"{results['soc_est'][0]*100:.1f}%")
    print(f"  SOC RMSE       : {metrics['soc_rmse']*100:.3f}%")
    print(f"  Voltage RMSE   : {metrics['v_rmse']*1000:.2f} mV")
    print(f"\n  Output → {OUTPUT_PNG}")
    print("\n✓ SOC estimation complete.")
