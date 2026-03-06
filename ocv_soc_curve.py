import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from numpy.polynomial import polynomial as P
BASE_DIR = os.path.dirname(__file__)
DISCHARGE_CSV = os.path.join(BASE_DIR, 'bol_discharge_cycle.csv')
FULL_CSV = os.path.join(BASE_DIR, 'battery_alt_dataset', 'battery_alt_dataset', 'regular_alt_batteries', 'battery01.csv')
OUTPUT_TABLE = os.path.join(BASE_DIR, 'ocv_soc_table.csv')
OUTPUT_PNG = os.path.join(BASE_DIR, 'ocv_soc_curve.png')
REST_CURRENT_THRESHOLD = 0.05
print('=' * 70)
print('  OCV-SOC Curve Derivation  –  battery01 BoL Discharge')
print('=' * 70)
df = pd.read_csv(DISCHARGE_CSV)
print(f"\nLoaded discharge cycle: {len(df)} samples, duration {df['cycle_time_s'].iloc[-1]:.0f} s")
time_s = df['cycle_time_s'].values
voltage = df['voltage_load'].values
current = df['current_load'].values
temp_c = df['temperature_battery'].values
dt = np.diff(time_s)
avg_current = 0.5 * (current[:-1] + current[1:])
Q_extracted_As = np.sum(avg_current * dt)
Q_nom_Ah = Q_extracted_As / 3600.0
print(f'\nCoulomb-counting results:')
print(f'  Total charge extracted : {Q_extracted_As:.1f} A·s  ({Q_nom_Ah:.4f} Ah)')
print(f'  Mean discharge current : {current.mean():.4f} A')
print(f'  Duration               : {time_s[-1]:.0f} s  ({time_s[-1] / 60:.1f} min)')
soc = np.ones(len(time_s))
for k in range(1, len(time_s)):
    delta_q = 0.5 * (current[k - 1] + current[k]) * (time_s[k] - time_s[k - 1])
    soc[k] = soc[k - 1] - delta_q / Q_extracted_As
print(f'  SOC range              : {soc[-1]:.4f} → {soc[0]:.4f}')
pseudo_ocv = voltage.copy()
SKIP = 5
soc_clean = soc[SKIP:]
pseudo_ocv_clean = pseudo_ocv[SKIP:]
print(f'\nPseudo-OCV (terminal voltage) statistics:')
print(f'  V_max  = {pseudo_ocv_clean[0]:.3f} V  (SOC ≈ {soc_clean[0]:.3f})')
print(f'  V_min  = {pseudo_ocv_clean[-1]:.3f} V  (SOC ≈ {soc_clean[-1]:.3f})')
print('\n── Rest-period OCV extraction from full dataset ──')
print('Loading full battery01.csv …')
df_full = pd.read_csv(FULL_CSV)
df_full['start_time'] = pd.to_datetime(df_full['start_time'])
first_session = df_full['start_time'].min()
bol_full = df_full[df_full['start_time'] == first_session].copy()
print(f'  BoL session rows: {len(bol_full)}')
bol_full['mode_block'] = (bol_full['mode'] != bol_full['mode'].shift()).cumsum()
rest_blocks = bol_full[bol_full['mode'] == 0.0]['mode_block'].unique()
print(f'  Rest blocks found: {len(rest_blocks)}')
rest_ocv_points = []
bol_full = bol_full.sort_values('time').reset_index(drop=True)
bol_time = bol_full['time'].values
bol_curr = bol_full['current_load'].values
bol_mode = bol_full['mode'].values
bol_volt = bol_full['voltage_load'].values
bol_block = bol_full['mode_block'].values
cumulative_Ah = np.zeros(len(bol_full))
for i in range(1, len(bol_full)):
    dt_i = bol_time[i] - bol_time[i - 1]
    if dt_i < 0 or dt_i > 60:
        continue
    if bol_mode[i] == -1.0:
        avg_i = 0.5 * (bol_curr[i - 1] + bol_curr[i])
        cumulative_Ah[i] = cumulative_Ah[i - 1] + avg_i * dt_i / 3600.0
    else:
        cumulative_Ah[i] = cumulative_Ah[i - 1]
total_discharged_Ah = cumulative_Ah.max()
print(f'  Total discharged (BoL session): {total_discharged_Ah:.4f} Ah')
for blk_id in rest_blocks:
    blk_mask = bol_block == blk_id
    blk_indices = np.where(blk_mask)[0]
    if len(blk_indices) < 5:
        continue
    first_idx = blk_indices[0]
    if first_idx == 0:
        continue
    preceding_mode = bol_mode[first_idx - 1]
    if preceding_mode != -1.0:
        continue
    n_tail = max(1, len(blk_indices) // 5)
    tail_indices = blk_indices[-n_tail:]
    rest_v = np.nanmean(bol_volt[tail_indices])
    ah_at_rest = cumulative_Ah[first_idx]
    soc_at_rest = 1.0 - ah_at_rest / total_discharged_Ah if total_discharged_Ah > 0 else np.nan
    if not np.isnan(rest_v) and rest_v > 0:
        rest_ocv_points.append((soc_at_rest, rest_v))
rest_ocv_points = sorted(rest_ocv_points, key=lambda x: x[0], reverse=True)
print(f'  Rest-OCV points extracted: {len(rest_ocv_points)}')
for (soc_r, v_r) in rest_ocv_points:
    print(f'    SOC = {soc_r:.3f}   OCV = {v_r:.3f} V')
rest_soc_arr = np.array([p[0] for p in rest_ocv_points]) if rest_ocv_points else np.array([])
rest_ocv_arr = np.array([p[1] for p in rest_ocv_points]) if rest_ocv_points else np.array([])
print('\n── Fitting parametric OCV model ──')
POLY_DEGREE = 8
coeffs = np.polyfit(soc_clean, pseudo_ocv_clean, deg=POLY_DEGREE)
poly_model = np.poly1d(coeffs)
ocv_fitted = poly_model(soc_clean)
residuals = pseudo_ocv_clean - ocv_fitted
rmse = np.sqrt(np.mean(residuals ** 2))
mae = np.mean(np.abs(residuals))
max_err = np.max(np.abs(residuals))
print(f'  Polynomial degree : {POLY_DEGREE}')
print(f'  Fit RMSE          : {rmse * 1000:.2f} mV')
print(f'  Fit MAE           : {mae * 1000:.2f} mV')
print(f'  Fit Max Error     : {max_err * 1000:.2f} mV')
print(f'\n  Polynomial coefficients (highest degree first):')
for (i, c) in enumerate(coeffs):
    print(f'    a{POLY_DEGREE - i} = {c:+.8e}')
print('\n── Generating OCV-SOC lookup table ──')
soc_lut = np.linspace(0.0, 1.0, 101)
ocv_lut = poly_model(soc_lut)
ocv_lut = np.clip(ocv_lut, pseudo_ocv_clean.min() - 0.1, pseudo_ocv_clean.max() + 0.1)
lut_df = pd.DataFrame({'SOC_pct': (soc_lut * 100).astype(int), 'SOC': np.round(soc_lut, 4), 'OCV_V': np.round(ocv_lut, 4)})
lut_df.to_csv(OUTPUT_TABLE, index=False)
print(f'  Saved 101-point table → {OUTPUT_TABLE}')
print(f'  OCV(SOC=0%)  = {ocv_lut[0]:.4f} V')
print(f'  OCV(SOC=50%) = {ocv_lut[50]:.4f} V')
print(f'  OCV(SOC=100%)= {ocv_lut[100]:.4f} V')
(fig, axes) = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('OCV-SOC Curve Derivation  –  battery01 BoL', fontsize=14, fontweight='bold')
ax = axes[0, 0]
ax.plot(soc_clean * 100, pseudo_ocv_clean, color='#1f77b4', linewidth=1.2, label='Terminal V (pseudo-OCV)')
ax.set_xlabel('SOC (%)')
ax.set_ylabel('Voltage (V)')
ax.set_title('(a) Pseudo-OCV from CC Discharge')
ax.grid(True, linestyle='--', alpha=0.5)
ax.legend(fontsize=9)
ax.invert_xaxis()
ax = axes[0, 1]
ax.plot(soc_lut * 100, ocv_lut, color='#ff7f0e', linewidth=2.0, label=f'Poly fit (deg {POLY_DEGREE})')
ax.plot(soc_clean * 100, pseudo_ocv_clean, color='#1f77b4', linewidth=0.8, alpha=0.5, label='Measured')
if len(rest_ocv_arr) > 0:
    ax.scatter(rest_soc_arr * 100, rest_ocv_arr, color='#d62728', s=60, zorder=5, edgecolors='k', label='Rest-OCV points')
ax.set_xlabel('SOC (%)')
ax.set_ylabel('OCV (V)')
ax.set_title('(b) Fitted OCV Model + Rest-OCV Points')
ax.grid(True, linestyle='--', alpha=0.5)
ax.legend(fontsize=9)
ax.invert_xaxis()
ax = axes[1, 0]
ax.plot(soc_clean * 100, residuals * 1000, color='#2ca02c', linewidth=0.8)
ax.axhline(0, color='k', linewidth=0.5, linestyle='--')
ax.fill_between(soc_clean * 100, residuals * 1000, alpha=0.3, color='#2ca02c')
ax.set_xlabel('SOC (%)')
ax.set_ylabel('Residual (mV)')
ax.set_title(f'(c) Fit Residuals  (RMSE = {rmse * 1000:.1f} mV)')
ax.grid(True, linestyle='--', alpha=0.5)
ax.invert_xaxis()
ax = axes[1, 1]
ax.plot(time_s / 60.0, soc * 100, color='#9467bd', linewidth=1.5)
ax.set_xlabel('Time (min)')
ax.set_ylabel('SOC (%)')
ax.set_title('(d) Coulomb-Counting SOC vs Time')
ax.grid(True, linestyle='--', alpha=0.5)
ax.set_ylim(-5, 105)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(OUTPUT_PNG, dpi=150)
print(f'\n  Plot saved → {OUTPUT_PNG}')
plt.show()
protocol = '\n═══════════════════════════════════════════════════════════════════════════\n  RECOMMENDED LAB TEST PROTOCOL FOR ROBUST OCV-SOC ESTIMATION\n═══════════════════════════════════════════════════════════════════════════\n\n  OBJECTIVE\n  ─────────\n  Establish a ground-truth OCV-SOC curve at beginning-of-life (BoL) for\n  a Li-ion cell / pack, to serve as a reference for model-based SOC\n  estimation (EKF, LSTM, etc.).\n\n  EQUIPMENT\n  ─────────\n  • Programmable battery cycler (e.g., Arbin, Maccor, Neware)\n  • Thermal chamber set to 25 °C (±1 °C)\n  • 4-wire voltage sensing on cell\n  • Data logger sampling ≥ 1 Hz\n\n  PROCEDURE\n  ─────────\n  1.  CONDITIONING  (2–3 full CC-CV charge / CC discharge cycles at C/2)\n      ─  Verify capacity stabilisation.\n\n  2.  FULL CHARGE\n      ─  CC at C/2 to upper cutoff voltage (e.g., 4.2 V/cell).\n      ─  CV hold until I < C/20.\n      ─  Rest 2 h → record OCV at SOC = 100 %.\n\n  3.  INCREMENTAL DISCHARGE (GITT-style)\n      ─  Discharge at C/5 for a Δ SOC = 5 % pulse (e.g., 12 min at C/5).\n      ─  Rest for 60 min (or until |dV/dt| < 0.5 mV min⁻¹).\n      ─  Record settled voltage → this is OCV at current SOC.\n      ─  Repeat until lower cutoff (e.g., 2.5 V/cell).\n\n  4.  REVERSE SWEEP (OPTIONAL — for hysteresis characterisation)\n      ─  Charge in 5 % SOC increments at C/5.\n      ─  Rest 60 min between each pulse.\n      ─  Record OCV → produces charge-direction OCV curve.\n\n  5.  TEMPERATURE VARIATION (OPTIONAL)\n      ─  Repeat steps 2–3 at 0 °C, 10 °C, 35 °C, 45 °C.\n      ─  Fit OCV = f(SOC, T) → captures thermal sensitivity.\n\n  DELIVERABLES\n  ────────────\n  •  21-point (5 % increments) OCV-SOC lookup table per temperature.\n  •  Polynomial fit coefficients (degree 7–9).\n  •  Hysteresis band width (if reverse sweep performed).\n  •  Capacity estimate Q_nom from coulomb counting.\n\n  NOTES\n  ─────\n  •  Use C/20 or lower C-rate for the most accurate pseudo-OCV curve.\n  •  For the dataset at hand (NASA randomized battery, ~2.5 A CC\n     discharge on a ~5 Ah cell), the C-rate is roughly C/2.  This gives\n     a reasonable pseudo-OCV but with ≈50–200 mV IR-drop bias.\n  •  The GITT approach (step 3) eliminates the IR-drop entirely.\n\n═══════════════════════════════════════════════════════════════════════════\n'
print(protocol)
protocol_path = os.path.join(BASE_DIR, 'ocv_lab_protocol.txt')
with open(protocol_path, 'w', encoding='utf-8') as f:
    f.write(protocol)
print(f'  Lab protocol saved → {protocol_path}')
print('\n✓ OCV-SOC curve derivation complete.')