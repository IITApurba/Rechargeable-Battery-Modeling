import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ECM_JSON = os.path.join(BASE_DIR, 'ecm_parameters.json')
OCV_TABLE_CSV = os.path.join(BASE_DIR, 'ocv_soc_table.csv')
DISCHARGE_CSV = os.path.join(BASE_DIR, 'bol_discharge_cycle.csv')
OUTPUT_PNG = os.path.join(BASE_DIR, 'soc_observer_results.png')
DEFAULT_K = 0.01

def load_ecm_parameters(path: str) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def load_ocv_table(path: str):
    lut = pd.read_csv(path)
    soc_arr = lut['SOC'].values
    ocv_arr = lut['OCV_V'].values
    return interp1d(soc_arr, ocv_arr, kind='linear', fill_value='extrapolate')
_ocv_interp = None

def ocv_from_soc(soc: float) -> float:
    return float(_ocv_interp(np.clip(soc, 0.0, 1.0)))

def get_ecm_params(soc: float, windowed_fits: list) -> tuple:
    best = None
    best_dist = float('inf')
    for w in windowed_fits:
        d = abs(w['soc_mid'] - soc)
        if d < best_dist:
            best_dist = d
            best = w
    return (best['R0_ohm'], best['Rp_ohm'], best['Cp_F'])

def ecm_predict_voltage(soc: float, Vp: float, I: float, R0: float) -> float:
    return ocv_from_soc(soc) - I * R0 - Vp

def luenberger_step(soc_prev: float, Vp_prev: float, I_k: float, V_meas: float, dt: float, Q_nom_As: float, windowed_fits: list, K: float=DEFAULT_K) -> tuple:
    soc_pred = soc_prev - I_k * dt / Q_nom_As
    (R0, Rp, Cp) = get_ecm_params(soc_pred, windowed_fits)
    tau = max(Rp * Cp, 1e-06)
    dVp = (I_k / max(Cp, 1e-06) - Vp_prev / tau) * dt
    Vp_new = Vp_prev + dVp
    V_pred = ecm_predict_voltage(soc_pred, Vp_new, I_k, R0)
    soc_corr = soc_pred + K * (V_meas - V_pred)
    soc_corr = np.clip(soc_corr, 0.0, 1.0)
    return (float(soc_corr), float(Vp_new), float(V_pred))

def run_observer(time_s: np.ndarray, current: np.ndarray, voltage: np.ndarray, Q_nom_As: float, windowed_fits: list, soc0: float=1.0, K: float=DEFAULT_K) -> dict:
    n = len(time_s)
    soc_est = np.zeros(n)
    soc_coulomb = np.zeros(n)
    V_pred_arr = np.zeros(n)
    soc_est[0] = soc0
    soc_coulomb[0] = soc0
    V_pred_arr[0] = voltage[0]
    Vp = 0.0
    for k in range(1, n):
        dt = time_s[k] - time_s[k - 1]
        if dt <= 0:
            soc_est[k] = soc_est[k - 1]
            soc_coulomb[k] = soc_coulomb[k - 1]
            V_pred_arr[k] = V_pred_arr[k - 1]
            continue
        I_avg = 0.5 * (current[k - 1] + current[k])
        soc_coulomb[k] = soc_coulomb[k - 1] - I_avg * dt / Q_nom_As
        (soc_est[k], Vp, V_pred_arr[k]) = luenberger_step(soc_prev=soc_est[k - 1], Vp_prev=Vp, I_k=I_avg, V_meas=voltage[k], dt=dt, Q_nom_As=Q_nom_As, windowed_fits=windowed_fits, K=K)
    return {'soc_est': soc_est, 'soc_coulomb': soc_coulomb, 'V_pred': V_pred_arr, 'V_meas': voltage, 'time_s': time_s}

def simulate_new_cycle(csv_path: str, ecm_params: dict, K: float=DEFAULT_K, max_samples: int=10000) -> dict:
    df = pd.read_csv(csv_path, nrows=max_samples)
    mask = df['mode'] == -1.0
    df_dis = df.loc[mask].copy()
    if len(df_dis) == 0:
        raise ValueError('No discharge data found in the provided CSV.')
    t0 = df_dis['time'].values[0]
    time_s = df_dis['time'].values - t0
    voltage = df_dis['voltage_load'].values
    current = df_dis['current_load'].values
    Q_nom_As = ecm_params['metadata']['Q_nom_Ah'] * 3600.0
    return run_observer(time_s=time_s, current=current, voltage=voltage, Q_nom_As=Q_nom_As, windowed_fits=ecm_params['windowed_fits'], soc0=1.0, K=K)

def compute_metrics(results: dict) -> dict:
    soc_err = results['soc_est'] - results['soc_coulomb']
    v_err = results['V_pred'] - results['V_meas']
    return {'soc_rmse': float(np.sqrt(np.mean(soc_err ** 2))), 'soc_mae': float(np.mean(np.abs(soc_err))), 'v_rmse': float(np.sqrt(np.mean(v_err ** 2))), 'v_mae': float(np.mean(np.abs(v_err)))}

def plot_results(results: dict, metrics: dict, save_path: str):
    t_min = results['time_s'] / 60.0
    (fig, axes) = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    fig.suptitle('Luenberger Observer  –  Real-Time SOC Estimation', fontsize=14, fontweight='bold')
    ax = axes[0]
    ax.plot(t_min, results['soc_coulomb'] * 100, color='#1f77b4', linewidth=1.5, label='Coulomb Counting (ground truth)')
    ax.plot(t_min, results['soc_est'] * 100, color='#ff7f0e', linewidth=1.5, linestyle='--', label=f"Observer (RMSE={metrics['soc_rmse'] * 100:.2f}%)")
    ax.set_ylabel('SOC (%)')
    ax.set_title('(a)  State of Charge')
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(True, linestyle='--', alpha=0.4)
    ax = axes[1]
    ax.plot(t_min, results['V_meas'], color='#1f77b4', linewidth=1.0, label='V measured', alpha=0.8)
    ax.plot(t_min, results['V_pred'], color='#ff7f0e', linewidth=1.2, linestyle='--', label=f"V predicted (RMSE={metrics['v_rmse'] * 1000:.1f} mV)")
    ax.set_ylabel('Voltage (V)')
    ax.set_title('(b)  Terminal Voltage')
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(True, linestyle='--', alpha=0.4)
    ax = axes[2]
    soc_err_pct = (results['soc_est'] - results['soc_coulomb']) * 100
    ax.plot(t_min, soc_err_pct, color='#d62728', linewidth=1.0)
    ax.axhline(0, color='black', linewidth=0.5)
    ax.axhline(5, color='gray', linewidth=0.8, linestyle=':', label='±5% target')
    ax.axhline(-5, color='gray', linewidth=0.8, linestyle=':')
    ax.fill_between(t_min, -5, 5, color='green', alpha=0.07)
    ax.set_ylabel('SOC Error (%)')
    ax.set_xlabel('Time (min)')
    ax.set_title('(c)  SOC Estimation Error')
    ax.legend(fontsize=9)
    ax.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(save_path, dpi=150)
    print(f'  Plot saved → {save_path}')
    plt.show()
if __name__ == '__main__':
    print('=' * 70)
    print('  Luenberger Observer  –  Real-Time SOC Estimator')
    print('=' * 70)
    print('\n── Loading data ──')
    ecm_params = load_ecm_parameters(ECM_JSON)
    _ocv_interp = load_ocv_table(OCV_TABLE_CSV)
    Q_nom_Ah = ecm_params['metadata']['Q_nom_Ah']
    Q_nom_As = Q_nom_Ah * 3600.0
    windowed_fits = ecm_params['windowed_fits']
    print(f'  ECM parameters : {len(windowed_fits)} windowed fits loaded')
    print(f'  Q_nom          : {Q_nom_Ah:.4f} Ah  ({Q_nom_As:.1f} As)')
    print('\n── Loading BoL discharge cycle ──')
    df = pd.read_csv(DISCHARGE_CSV)
    time_s = df['cycle_time_s'].values
    voltage = df['voltage_load'].values
    current = df['current_load'].values
    print(f'  Samples        : {len(df)}')
    print(f'  Duration       : {time_s[-1]:.1f} s  ({time_s[-1] / 60:.1f} min)')
    print(f'\n── Running Luenberger Observer (K = {DEFAULT_K}) ──')
    results = run_observer(time_s=time_s, current=current, voltage=voltage, Q_nom_As=Q_nom_As, windowed_fits=windowed_fits, soc0=1.0, K=DEFAULT_K)
    metrics = compute_metrics(results)
    print('\n── Results ──')
    print(f"  SOC RMSE   : {metrics['soc_rmse'] * 100:.3f} %")
    print(f"  SOC MAE    : {metrics['soc_mae'] * 100:.3f} %")
    print(f"  Volt RMSE  : {metrics['v_rmse'] * 1000:.2f} mV")
    print(f"  Volt MAE   : {metrics['v_mae'] * 1000:.2f} mV")
    target_met = metrics['soc_rmse'] < 0.05
    print(f"\n  {('✓' if target_met else '✗')}  SOC RMSE {('<' if target_met else '≥')} 5% target  →  {('PASS' if target_met else 'FAIL')}")
    print('\n── Generating diagnostic plots ──')
    plot_results(results, metrics, OUTPUT_PNG)
    print('\n' + '=' * 70)
    print('  SUMMARY')
    print('=' * 70)
    print(f'  Observer type  : Luenberger (1RC ECM, SOC-adaptive params)')
    print(f'  Gain K         : {DEFAULT_K}')
    print(f'  Cycle duration : {time_s[-1] / 60:.1f} min  ({len(df)} samples)')
    print(f"  SOC range      : {results['soc_est'][-1] * 100:.1f}% → {results['soc_est'][0] * 100:.1f}%")
    print(f"  SOC RMSE       : {metrics['soc_rmse'] * 100:.3f}%")
    print(f"  Voltage RMSE   : {metrics['v_rmse'] * 1000:.2f} mV")
    print(f'\n  Output → {OUTPUT_PNG}')
    print('\n✓ SOC estimation complete.')