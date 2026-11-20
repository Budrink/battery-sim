"""Read immutable KIT result archives; explicit units and observation filters."""
import csv
import io
import math
import re
import zipfile
from datetime import datetime, timezone

CELL = re.compile(r'_(P\d{3}_([123])_S\d{2}_C\d{2})\.csv$')
# Exclude January recovery intervention, CU24+, and final changed air-cooling boundary.
CUTOFF_UNIX_S = datetime(2024, 1, 5, tzinfo=timezone.utc).timestamp()
PARAMETERS = (10, 11, 14, 15, 41, 42, 43, 49, 53, 54, 55, 61)
CONDITION_HOLDOUT = (42, 54)  # 1/3C charge + 1C discharge, full voltage window
NOMINAL_CAPACITY_AH = 3.0


def rows(archive, member):
    with archive.open(member) as stream:
        yield from csv.DictReader(io.TextIOWrapper(stream, encoding='utf-8-sig'), delimiter=';')


def configurations(raw, parameters=PARAMETERS):
    with zipfile.ZipFile(raw / 'cfg.zip') as archive:
        for member in sorted(archive.namelist()):
            match = CELL.search(member)
            if not member.startswith('cell_cfg_') or not match:
                continue
            row = next(rows(archive, member))
            if int(row['parameter_id']) in parameters:
                if row['cell_type'] != '3' or row['cell_used'] != '1':
                    raise ValueError(f'Unexpected model/status: {member}')
                yield match[1], row, member


def split(parameter, replicate, condition_holdout=CONDITION_HOLDOUT):
    if parameter in condition_holdout:
        return 'holdout_condition'
    return 'holdout_cell' if replicate == 3 else 'fit'


def capacity_observation(row):
    """Only measured 1A, 4.2->2.5V, C/20 cutoff RT check-up discharge."""
    if row['cyc_condition'] != '2' or row['cyc_charged'] != '0':
        return None, 'not_checkup_discharge'
    if float(row['timestamp_s']) >= CUTOFF_UNIX_S or int(row['num_cycles_checkup']) > 23:
        return None, 'after_first_series_boundary'
    required = ('timestamp_s', 'delta_q_dischg_Ah', 'total_q_chg_sum_Ah',
                'total_q_dischg_sum_Ah', 't_start_degC', 't_end_degC')
    if not all(math.isfinite(float(row[k])) for k in required):
        return None, 'nonfinite_observation'
    if not (abs(float(row['v_max_target_V']) - 4.2) < .001 and
            abs(float(row['v_min_target_V']) - 2.5) < .001 and
            abs(float(row['i_dischg_min_A']) + 1.) < .001 and
            abs(float(row['i_dischg_cutoff_A']) + .15) < .001):
        return None, 'different_capacity_protocol'
    if not all(20 <= float(row[k]) <= 30 for k in ('t_start_degC', 't_end_degC')):
        return None, 'checkup_temperature_outside_20_30C'
    capacity = -float(row['delta_q_dischg_Ah'])
    if not 0 < capacity <= 3.18:
        return None, 'invalid_measured_capacity'
    return dict(timestamp_s=float(row['timestamp_s']), timestamp_origin=int(row['timestamp_origin']),
                checkup_index=int(row['num_cycles_checkup']), capacity_ah=capacity,
                positive_charge_ah=float(row['total_q_chg_sum_Ah']),
                discharged_charge_ah=float(row['total_q_dischg_sum_Ah']),
                temperature_start_c=float(row['t_start_degC']),
                temperature_end_c=float(row['t_end_degC'])), None


def pulse_observation(row):
    # Each 61-point waveform repeats its resistance fields. Count it ONCE.
    if row['seq_nr'] != '0':
        return None, 'waveform_point'
    if float(row['timestamp_s']) >= CUTOFF_UNIX_S:
        return None, 'after_first_series_boundary'
    if float(row['soc_nom']) != 50:
        return None, 'other_soc'
    required = ('timestamp_s', 't_avg_degC', 'r_ref_10ms_mOhm', 'r_ref_1s_mOhm')
    if not all(math.isfinite(float(row[k])) for k in required):
        return None, 'nonfinite_observation'
    if not all(1 <= float(row[k]) <= 1000 for k in ('r_ref_10ms_mOhm', 'r_ref_1s_mOhm')):
        return None, 'invalid_pulse_resistance'
    return dict(timestamp_s=float(row['timestamp_s']), timestamp_origin=int(row['timestamp_origin']),
                at_room_temperature=int(row['is_rt']), after_charge=int(row['cyc_charged']),
                soc_percent=float(row['soc_nom']), temperature_c=float(row['t_avg_degC']),
                resistance_10ms_ohm=float(row['r_ref_10ms_mOhm']) * .001,
                resistance_1s_ohm=float(row['r_ref_1s_mOhm']) * .001), None
