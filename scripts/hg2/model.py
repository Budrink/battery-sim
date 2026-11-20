"""Conditional HG2 identification model, not a full electrothermal replay.

Healthy inventory is the exact solution of the qualified native R1 law.
Capacity retention = healthy fraction is an explicit observation hypothesis.
Calendar rates are nuisance rates for these fixture conditions; they are NOT
high-temperature Arrhenius coefficients or measured precursor concentrations.
"""
import csv
import json
from pathlib import Path
import numpy as np
from .fetch import digest

CALENDAR_GROUPS = ('25C_50SOC', '25C_90SOC', '40C_50SOC', '40C_90SOC')
# Conservative search constraint: no more than 0.1% healthy-stock loss per charge.
EPSILON_MAX = -np.log1p(-.001)
PARAMETER_NAMES = ('charge_degradation_per_nominal_charge',) + CALENDAR_GROUPS


def read_csv(path):
    with path.open() as stream:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]


def calendar_group(configuration):
    temperature = int(configuration['age_temp'])
    soc = int(configuration['age_soc']) if configuration['age_type'] == '1' else 50
    key=f'{temperature}C_{soc}SOC'
    # This index belongs only to the original four-group model. New series
    # retain their actual configuration; never alias cold/new SOC to a warm group.
    return CALENDAR_GROUPS.index(key) if key in CALENDAR_GROUPS else None


def load_cases(series_path):
    series = json.loads(series_path.read_text())
    cases = []
    for item in series['cases']:
        for kind in ('capacity', 'pulses'):
            path = series_path.parent / item[kind]['path']
            if digest(path) != item[kind]['output_sha256']:
                raise ValueError(f'Prepared-data checksum differs: {path}')
        cap = read_csv(series_path.parent / item['capacity']['path'])
        time = np.array([r['timestamp_s'] for r in cap])
        charge = np.array([r['positive_charge_ah'] for r in cap])
        measured = np.array([r['capacity_ah'] for r in cap])
        if len(time) < 2 or np.any(np.diff(time) <= 0) or np.any(np.diff(charge) < 0):
            raise ValueError('Invalid checkup sequence: ' + item['cell_id'])
        # Same measurement branch: RT, after charge, 50% SOC (prepared filter).
        pulses = [r for r in read_csv(series_path.parent / item['pulses']['path'])
                  if r['at_room_temperature'] == 1 and r['after_charge'] == 1
                  and 20 <= r['temperature_c'] <= 30]
        first_pulse = pulses[0]
        # No extrapolation of cumulative throughput beyond capacity observations.
        pulses = [r for r in pulses if time[0] <= r['timestamp_s'] <= time[-1]]
        pt = np.array([r['timestamp_s'] for r in pulses])
        cases.append(dict(id=item['cell_id'], split=item['split'], configuration=item['configuration'],
            group=calendar_group(item['configuration']), time=time, days=(time-time[0])/86400.,
            nominal_charges=(charge-charge[0])/series['nominal_capacity_ah'], capacity=measured,
            initial_capacity=measured[0], pulse_time=pt, pulse_days=(pt-time[0])/86400.,
            pulse_nominal_charges=(np.interp(pt,time,charge)-charge[0])/series['nominal_capacity_ah'],
            resistance=np.array([r['resistance_10ms_ohm'] for r in pulses]),
            resistance_1s=np.array([r['resistance_1s_ohm'] for r in pulses]),
            pulse_temperature_c=np.array([r['temperature_c'] for r in pulses]),
            initial_pulse_temperature_c=first_pulse['temperature_c'],
            initial_resistance_1s=first_pulse['resistance_1s_ohm'],
            initial_resistance=first_pulse['resistance_10ms_ohm']))
    return series, cases


def healthy(parameters, case, pulses=False):
    if case['group'] is None:raise ValueError('Case outside original four-group calendar law')
    days = case['pulse_days' if pulses else 'days']
    charges = case['pulse_nominal_charges' if pulses else 'nominal_charges']
    return np.exp(-parameters[0]*charges - parameters[1+case['group']]*days)


def capacity_residuals(parameters, cases):
    # Each physical cell has equal total weight; no leakage from held-out cells.
    fit = [c for c in cases if c['split'] == 'fit']
    return np.concatenate([(healthy(parameters,c)[1:] - c['capacity'][1:]/c['initial_capacity']) /
                           np.sqrt(len(c['capacity'])-1) for c in fit])


def resistance_prediction(parameters, ratio, case):
    h = healthy(parameters, case, True)
    return case['initial_resistance']/(h + ratio*(1-h))


def resistance_residuals(ratio, parameters, cases):
    return np.concatenate([(resistance_prediction(parameters, float(ratio[0]), c)-c['resistance']) /
                           c['initial_resistance']/np.sqrt(len(c['resistance']))
                           for c in cases if c['split']=='fit' and len(c['resistance'])])


def curves(parameters, ratio, cases, include_holdout=False):
    output=[]
    for c in cases:
        if not include_holdout and c['split'] != 'fit':
            continue
        predicted=c['initial_capacity']*healthy(parameters,c)
        rp=resistance_prediction(parameters,ratio,c)
        output.append(dict(id=c['id'], split=c['split'], configuration=c['configuration'],
            days=c['days'].tolist(), nominal_charges=c['nominal_charges'].tolist(),
            measured=c['capacity'].tolist(), predicted=predicted.tolist(),
            error_ah=(predicted-c['capacity']).tolist(),
            capacity_rmse_ah=float(np.sqrt(np.mean((predicted[1:]-c['capacity'][1:])**2))),
            pulse_days=c['pulse_days'].tolist(),
            measured_mohm=(1000*c['resistance']).tolist(), predicted_mohm=(1000*rp).tolist(),
            measured_1s_mohm=(1000*c['resistance_1s']).tolist(),
            resistance_rmse_mohm=float(1000*np.sqrt(np.mean((rp-c['resistance'])**2)))))
    return output
