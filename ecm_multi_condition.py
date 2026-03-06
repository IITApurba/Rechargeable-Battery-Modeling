import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.interpolate import interp1d
BASE_DIR = 'c:\\Users\\apurb\\OneDrive\\Desktop\\rechargable project'
CSV_PATH = os.path.join(BASE_DIR, 'battery_alt_dataset', 'battery_alt_dataset', 'regular_alt_batteries', 'battery01.csv')
OCV_TABLE = os.path.join(BASE_DIR, 'ocv_soc_table.csv')
OUTPUT_PNG_R0 = os.path.join(BASE_DIR, 'ecm_r0_comparison.png')
OUTPUT_PNG_RP = os.path.join(BASE_DIR, 'ecm_rp_comparison.png')
lut = pd.read_csv(OCV_TABLE)
ocv_interp = interp1d(lut['SOC'].values, lut['OCV_V'].values, kind='linear', fill_value='extrapolate')

def ecm_1rc_simulate(time_arr, current_arr, ocv_arr, R0, Rp, Cp):
    n = len(time_arr)
    Vp = np.zeros(n)
    tau = max(Rp * Cp, 0.001)
    for k in range(1, n):
        dt_k = time_arr[k] - time_arr[k - 1]
        if dt_k <= 0:
            Vp[k] = Vp[k - 1]
            continue
        alpha = np.exp(-dt_k / tau)
        Vp[k] = Vp[k - 1] * alpha + current_arr[k - 1] * Rp * (1 - alpha)
    return ocv_arr - current_arr * R0 - Vp

def fit_ecm(t, I, V, ocv):

    def model(x_dummy, R0, Rp, Cp):
        return ecm_1rc_simulate(t - t[0], I, ocv, R0, Rp, Cp)
    overpotential = ocv - V
    I_mean = np.mean(np.abs(I)) + 1e-06
    R0_est = max(np.median(overpotential) / I_mean, 0.001)
    p0 = [R0_est, R0_est * 0.5, 1000.0]
    bounds = ([0.0001, 0.0001, 10.0], [1.0, 1.0, 100000.0])
    try:
        (popt, _) = curve_fit(model, xdata=None, ydata=V, p0=p0, bounds=bounds, maxfev=1000)
        return popt
    except Exception as e:
        return p0
sessions_to_run = [{'time': '2022-11-02 14:35:00', 'label': 'Baseline (~34°C, 9.8A)'}, {'time': '2022-10-31 10:55:00', 'label': 'Low Current (~34°C, 6.9A)'}, {'time': '2022-11-08 10:51:00', 'label': 'High Temp (~40°C, 9.8A)'}, {'time': '2022-11-11 16:07:00', 'label': 'Low Temp (~31°C, 9.7A)'}]
print('Loading data (this may take a minute color)...')
full_df = pd.read_csv(CSV_PATH, usecols=['start_time', 'time', 'mode', 'voltage_load', 'current_load'])
full_df['start_time'] = pd.to_datetime(full_df['start_time']).dt.strftime('%Y-%m-%d %H:%M:%S')
results = []
for s in sessions_to_run:
    print(f"Analyzing: {s['label']} ...")
    df_s = full_df[full_df['start_time'] == s['time']].copy()
    df_dis = df_s[df_s['mode'] == -1.0].copy()
    if len(df_dis) < 500:
        print(f"  Warning: Only {len(df_dis)} samples found for {s['label']}, skipping.")
        continue
    if len(df_dis) > 2000:
        df_dis = df_dis.iloc[::2]
    t = df_dis['time'].values
    V = df_dis['voltage_load'].values
    I = df_dis['current_load'].values
    dt = np.diff(t)
    dt = np.append(dt, dt[-1])
    Q_session = np.sum(np.abs(I) * dt)
    soc = 1.0 - np.cumsum(np.abs(I) * dt) / Q_session
    soc = np.clip(soc, 0, 1)
    ocv = ocv_interp(soc)
    n_seg = 6
    seg_size = len(df_dis) // n_seg
    param_sweep = []
    for i in range(n_seg):
        idx = slice(i * seg_size, (i + 1) * seg_size)
        (t_seg, I_seg, V_seg, ocv_seg, soc_seg) = (t[idx], I[idx], V[idx], ocv[idx], soc[idx])
        if len(t_seg) < 20:
            continue
        p = fit_ecm(t_seg, I_seg, V_seg, ocv_seg)
        param_sweep.append({'soc': np.mean(soc_seg), 'R0': p[0], 'Rp': p[1], 'Cp': p[2]})
    results.append({'label': s['label'], 'data': param_sweep})
print('Generating comparison plots...')
plt.figure(figsize=(10, 6))
for res in results:
    s = [d['soc'] * 100 for d in res['data']]
    r0 = [d['R0'] * 1000 for d in res['data']]
    plt.plot(s, r0, 'o-', label=res['label'], linewidth=2)
plt.title('Ohmic Resistance (R0) Sensitivity Analysis', fontsize=14, fontweight='bold')
plt.xlabel('SOC (%)', fontsize=12)
plt.ylabel('R0 (mΩ)', fontsize=12)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.gca().invert_xaxis()
plt.savefig(OUTPUT_PNG_R0, dpi=150)
print(f'  Saved -> {OUTPUT_PNG_R0}')
plt.figure(figsize=(10, 6))
for res in results:
    s = [d['soc'] * 100 for d in res['data']]
    rp = [d['Rp'] * 1000 for d in res['data']]
    plt.plot(s, rp, 's--', label=res['label'], linewidth=2)
plt.title('Polarization Resistance (Rp) Sensitivity Analysis', fontsize=14, fontweight='bold')
plt.xlabel('SOC (%)', fontsize=12)
plt.ylabel('Rp (mΩ)', fontsize=12)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.gca().invert_xaxis()
plt.savefig(OUTPUT_PNG_RP, dpi=150)
print(f'  Saved -> {OUTPUT_PNG_RP}')
print('\n✓ Identification across different conditions complete.')