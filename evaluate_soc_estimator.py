import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from soc_estimator_observer import load_ecm_parameters, load_ocv_table, run_observer, DEFAULT_K
import soc_estimator_observer as _obs
ECM_JSON = os.path.join(BASE_DIR, 'ecm_parameters.json')
OCV_TABLE_CSV = os.path.join(BASE_DIR, 'ocv_soc_table.csv')
DISCHARGE_CSV = os.path.join(BASE_DIR, 'bol_discharge_cycle.csv')
OUTPUT_PNG = os.path.join(BASE_DIR, 'evaluation_results.png')

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))

def capacity_error(time_s: np.ndarray, current: np.ndarray, Q_nom_Ah: float) -> dict:
    Q_meas_As = float(np.trapz(current, time_s))
    Q_meas_Ah = Q_meas_As / 3600.0
    abs_err = abs(Q_meas_Ah - Q_nom_Ah)
    pct_err = abs_err / Q_nom_Ah * 100.0 if Q_nom_Ah != 0 else 0.0
    return {'Q_meas_Ah': round(Q_meas_Ah, 4), 'Q_nom_Ah': round(Q_nom_Ah, 4), 'abs_error_Ah': round(abs_err, 4), 'pct_error': round(pct_err, 2)}

def plot_evaluation(results: dict, metrics: dict, cap: dict, save_path: str):
    t_min = results['time_s'] / 60.0
    (fig, (ax_soc, ax_verr)) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('SOC Estimator Evaluation', fontsize=15, fontweight='bold')
    ax_soc.plot(t_min, results['soc_coulomb'] * 100, color='#1f77b4', linewidth=1.8, label='True SOC (Coulomb counting)')
    ax_soc.plot(t_min, results['soc_est'] * 100, color='#ff7f0e', linewidth=1.8, linestyle='--', label='Estimated SOC (Observer)')
    ax_soc.set_xlabel('Time (min)', fontsize=11)
    ax_soc.set_ylabel('SOC (%)', fontsize=11)
    ax_soc.set_title('(a)  Estimated SOC  vs.  True SOC', fontsize=12)
    ax_soc.legend(fontsize=9, loc='upper right')
    ax_soc.grid(True, linestyle='--', alpha=0.4)
    soc_text = f"SOC RMSE: {metrics['soc_rmse'] * 100:.3f}%\nSOC MAE:  {metrics['soc_mae'] * 100:.3f}%"
    ax_soc.text(0.03, 0.06, soc_text, transform=ax_soc.transAxes, fontsize=9, verticalalignment='bottom', bbox=dict(boxstyle='round,pad=0.4', facecolor='wheat', alpha=0.8))
    v_err = (results['V_pred'] - results['V_meas']) * 1000
    ax_verr.plot(t_min, v_err, color='#d62728', linewidth=0.9, alpha=0.85)
    ax_verr.axhline(0, color='black', linewidth=0.6)
    tol_mv = 50
    ax_verr.axhline(tol_mv, color='gray', linewidth=0.8, linestyle=':', label=f'±{tol_mv} mV')
    ax_verr.axhline(-tol_mv, color='gray', linewidth=0.8, linestyle=':')
    ax_verr.fill_between(t_min, -tol_mv, tol_mv, color='green', alpha=0.06)
    ax_verr.set_xlabel('Time (min)', fontsize=11)
    ax_verr.set_ylabel('Voltage Error (mV)', fontsize=11)
    ax_verr.set_title('(b)  Voltage Error Residuals  (V_pred − V_meas)', fontsize=12)
    ax_verr.legend(fontsize=9)
    ax_verr.grid(True, linestyle='--', alpha=0.4)
    v_text = f"V RMSE: {metrics['v_rmse'] * 1000:.2f} mV\nV MAE:  {metrics['v_mae'] * 1000:.2f} mV"
    ax_verr.text(0.03, 0.06, v_text, transform=ax_verr.transAxes, fontsize=9, verticalalignment='bottom', bbox=dict(boxstyle='round,pad=0.4', facecolor='wheat', alpha=0.8))
    plt.tight_layout(rect=[0, 0.0, 1, 0.93])
    plt.savefig(save_path, dpi=150)
    print(f'\n  Plot saved → {save_path}')
    plt.show()
if __name__ == '__main__':
    print('=' * 70)
    print('  SOC Estimator — Evaluation Script')
    print('=' * 70)
    print('\n── Loading data ──')
    ecm_params = load_ecm_parameters(ECM_JSON)
    _obs._ocv_interp = load_ocv_table(OCV_TABLE_CSV)
    Q_nom_Ah = ecm_params['metadata']['Q_nom_Ah']
    Q_nom_As = Q_nom_Ah * 3600.0
    windowed_fits = ecm_params['windowed_fits']
    print(f'  ECM parameters : {len(windowed_fits)} windowed fits')
    print(f'  Q_nom          : {Q_nom_Ah:.4f} Ah  ({Q_nom_As:.1f} As)')
    df = pd.read_csv(DISCHARGE_CSV)
    time_s = df['cycle_time_s'].values
    voltage = df['voltage_load'].values
    current = df['current_load'].values
    print(f'  Samples        : {len(df)}')
    print(f'  Duration       : {time_s[-1]:.1f} s  ({time_s[-1] / 60:.1f} min)')
    print(f'\n── Running Luenberger Observer (K = {DEFAULT_K}) ──')
    results = run_observer(time_s=time_s, current=current, voltage=voltage, Q_nom_As=Q_nom_As, windowed_fits=windowed_fits, soc0=1.0, K=DEFAULT_K)
    soc_rmse_val = rmse(results['soc_coulomb'], results['soc_est'])
    soc_mae_val = mae(results['soc_coulomb'], results['soc_est'])
    v_rmse_val = rmse(results['V_meas'], results['V_pred'])
    v_mae_val = mae(results['V_meas'], results['V_pred'])
    metrics = {'soc_rmse': soc_rmse_val, 'soc_mae': soc_mae_val, 'v_rmse': v_rmse_val, 'v_mae': v_mae_val}
    cap = capacity_error(time_s, current, Q_nom_Ah)
    print('\n' + '─' * 50)
    print('  EVALUATION RESULTS')
    print('─' * 50)
    print(f"  {'Metric':<28s} {'Value':>14s}")
    print(f"  {'─' * 28} {'─' * 14}")
    print(f"  {'SOC RMSE':<28s} {soc_rmse_val * 100:>12.3f} %")
    print(f"  {'SOC MAE':<28s} {soc_mae_val * 100:>12.3f} %")
    print(f"  {'Voltage RMSE':<28s} {v_rmse_val * 1000:>10.2f}  mV")
    print(f"  {'Voltage MAE':<28s} {v_mae_val * 1000:>10.2f}  mV")
    print(f"  {'─' * 28} {'─' * 14}")
    print(f"  {'Measured capacity':<28s} {cap['Q_meas_Ah']:>10.4f}  Ah")
    print(f"  {'Nominal capacity':<28s} {cap['Q_nom_Ah']:>10.4f}  Ah")
    print(f"  {'Capacity abs. error':<28s} {cap['abs_error_Ah']:>10.4f}  Ah")
    print(f"  {'Capacity error':<28s} {cap['pct_error']:>12.2f} %")
    print('─' * 50)
    target_met = soc_rmse_val < 0.05
    print(f"\n  {('✓' if target_met else '✗')}  SOC RMSE {('<' if target_met else '≥')} 5%  →  {('PASS' if target_met else 'FAIL')}")
    print('\n── Generating evaluation plots ──')
    plot_evaluation(results, metrics, cap, OUTPUT_PNG)
    print('\n✓ Evaluation complete.')