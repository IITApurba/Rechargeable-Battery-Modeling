import pandas as pd
import os
path = 'c:\\Users\\apurb\\OneDrive\\Desktop\\rechargable project\\battery_alt_dataset\\battery_alt_dataset\\regular_alt_batteries\\battery01.csv'
chunks = pd.read_csv(path, usecols=['start_time', 'temperature_battery', 'current_load', 'mode'], chunksize=100000)
sessions = {}
print('Scanning sessions...')
for chunk in chunks:
    chunk['start_time'] = pd.to_datetime(chunk['start_time'])
    for (name, group) in chunk.groupby('start_time'):
        if name not in sessions:
            sessions[name] = {'temp': [], 'curr': [], 'has_discharge': False}
        sessions[name]['temp'].append(group['temperature_battery'].mean())
        sessions[name]['curr'].append(group['current_load'].mean())
        if (group['mode'] == -1.0).any():
            sessions[name]['has_discharge'] = True
print(f"{'Start Time':<25} | {'Avg Temp':<10} | {'Avg Curr':<10} | {'Discharge?'}")
print('-' * 65)
for (st, data) in sessions.items():
    avg_t = sum(data['temp']) / len(data['temp'])
    avg_c = sum(data['curr']) / len(data['curr'])
    disp_c = f'{avg_c:.2f}A'
    disp_t = f'{avg_t:.1f}C'
    print(f"{str(st):<25} | {disp_t:<10} | {disp_c:<10} | {data['has_discharge']}")