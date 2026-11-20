"""Turnigy source-boundary replay using the cycler's original step clock.

MAT rows retain their published timestamps. A constant-current step can start
before its first saved row: initialize charge and RC from that declared elapsed
step, not from measured voltage. No synthetic target rows are added. This is
an explicit constant-current prehistory assumption, not a recovered waveform.
"""
import argparse
import copy
import csv
from decimal import Decimal
import json
from pathlib import Path
import re

import numpy as np

from .characterization import load, first_counter_segment, evaluate
from .sources import digest, save
from .splits import Policy

MODEL = 'turnigy-graphene-5000mah-65c'


def elapsed_seconds(value):
    h, m, s = map(float, value.split(':'))
    if h < 0 or not 0 <= m < 60 or not 0 <= s < 60:
        raise ValueError('Invalid source step clock')
    return h * 3600 + m * 60 + s


def csv_first_row(path):
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            if line.startswith('Time Stamp,'):
                header = next(csv.reader([line]))
                next(stream)  # units
                return dict(zip(header, next(csv.reader(stream))))
    raise ValueError('Missing original CSV columns')


def printed_equal(text, value):
    tolerance = max(1e-8, .5 * 10.**Decimal(text).as_tuple().exponent)
    return abs(float(text) - value) <= tolerance + 1e-10


def csv_boundary_row(path, trace):
    """Match a three-row prefix; some publisher MAT files omit CSV row zero."""
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            if line.startswith('Time Stamp,'):
                header = next(csv.reader([line])); next(stream)
                reader = csv.reader(stream)
                rows = [dict(zip(header, next(reader))) for _ in range(5)]
                break
        else:
            raise ValueError('Missing CSV clock evidence')
    for start in range(3):
        sample = rows[start:start+3]
        clock = np.array([elapsed_seconds(r['Prog Time']) for r in sample])
        clock -= clock[0]
        if not np.allclose(clock, trace['time'][:3]-trace['time'][0], atol=2e-4, rtol=0):
            continue
        if all(printed_equal(r[key], trace[field][j]) for j,r in enumerate(sample)
               for key,field in [('Current','current'),('Voltage','voltage')]):
            return sample[0], start
    raise ValueError('No matching original CSV/MAT initial three-row clock and values')


def initial_boundary(first, current, voltage):
    """Only CC discharge and rest are supported; never infer SOC from voltage."""
    for key, value in [('Current', current), ('Voltage', voltage)]:
        if not printed_equal(first[key], value):
            raise ValueError('MAT and original CSV initial samples disagree')
    elapsed = elapsed_seconds(first['Step Time'])
    state = first['Status'].strip()
    if state == 'PAU' and abs(current) < .001:
        return dict(charge_ah=0., elapsed_cc_s=0., current_a=0., status=state,
                    recorded_step_elapsed_s=elapsed)
    if state == 'TABLE' and elapsed <= 3 and abs(float(first['Capacity'])) <= .001:
        # A changing drive waveform is not a constant-current step. Preserve
        # the prior first-observation state; do not invent its missing input.
        return dict(charge_ah=0., elapsed_cc_s=0., current_a=0., status=state,
                    recorded_step_elapsed_s=elapsed, prehistory_qualified=False,
                    note='Unchanged initial RC/SOC assumption; dynamic startup not reconstructed')
    if state != 'DCH' or current >= 0 or not 0 <= elapsed <= 120:
        raise ValueError('Unqualified initial boundary; no assumed full-charge reset')
    return dict(charge_ah=current * elapsed / 3600, elapsed_cc_s=elapsed,
                current_a=current, status=state, recorded_step_elapsed_s=elapsed)


def read(path, policy):
    policy.allow_calibration_read(path)
    full = load(path)
    trace = first_counter_segment(full)
    name = re.sub(r'_-?\d+degC_Turnigy_Graphene$', '', path.stem.split(' ', 1)[1]) + '.csv'
    csv_path = path.with_name(name)
    manifest = json.loads((policy.source / 'source-manifest.json').read_text())
    entry = next(r for r in manifest['files'] if r['path'] == str(csv_path.relative_to(policy.source)))
    if digest(csv_path) != entry['metadata']['content_details']['sha256_hash']:
        raise ValueError('Original CSV changed')
    first, csv_start = csv_boundary_row(csv_path, full)
    if first['Status'].strip() == 'DCH' and not any(k in name for k in ('Dis_', 'C20DisCh')):
        raise ValueError('CC prehistory is allowed only for declared constant-current protocols')
    boundary = initial_boundary(first, full['current'][0], full['voltage'][0])
    boundary['matching_csv_row_index'] = csv_start
    trace['ah'] += boundary['charge_ah']
    trace.update(current_interpolation='right_hold', initial_boundary=boundary,
                 csv_source=str(csv_path), csv_sha256=digest(csv_path))
    return trace


def predict(model, trace):
    metrics, voltage = evaluate(model, trace)
    b = trace['initial_boundary']
    initial_rc = model['r1_ohm'] * b['current_a'] * -np.expm1(-b['elapsed_cc_s'] / model['tau_s'])
    voltage += initial_rc * np.exp(-(trace['time'] - trace['time'][0]) / model['tau_s'])
    error = voltage - trace['voltage']
    t = trace['time']
    metrics.update(voltage_rmse_v=float(np.sqrt(np.mean(error**2))),
                   voltage_bias_v=float(np.mean(error)), voltage_max_abs_v=float(abs(error).max()),
                   time_rmse_v=float(np.sqrt(np.trapz(error**2, t) / (t[-1] - t[0]))),
                   initial_boundary=b, initial_rc_voltage_v=float(initial_rc),
                   csv_source=trace['csv_source'], csv_sha256=trace['csv_sha256'])
    return metrics, voltage


def replay(prior_path, previous_run, output):
    prior = json.loads(prior_path.read_text())
    if prior['model_id'] != MODEL:
        raise ValueError('Model-specific boundary adapter')
    policy = Policy(Path(prior['split_policy']['path']), Path(prior['source']), MODEL)
    previous = json.loads((previous_run / 'report.json').read_text())
    output.mkdir(parents=True, exist_ok=False)
    for name in ('turnigy.py', 'characterization.py', 'splits.py', 'sources.py'):
        (output / name).write_text(Path(__file__).with_name(name).read_text())
    save(output / 'source.json', dict(prior=str(prior_path), prior_sha256=digest(prior_path),
        previous_run=str(previous_run), previous_report_sha256=digest(previous_run/'report.json'),
        parameters_refitted=False, final_validation_opened=False,
        assumption='Full-charge initial protocol boundary; constant measured initial discharge current over original CSV Step Time. Original MAT timestamps and target rows unchanged.'))
    status = dict(kind='electrical', model=MODEL, run=output.name, status='running', cases=[],
        stage='Frozen parameters; original cycler step-clock initialization',
        holdout='50 final experiments sealed', assessment='Source-boundary diagnostic; no parameter refit')
    save(output / 'status.json', status)
    results = {}
    for group, files in previous.items():
        results[group] = {}
        model = prior['temperature_groups'][group]
        for name, old in files.items():
            path = policy.source / 'raw' / group / name
            trace = read(path, policy)
            metrics, voltage = predict(model, trace)
            metrics.update(split=old['split'], prior_row_rmse_v=old['voltage_rmse_v'],
                           full_input_qualified=metrics['counter_vs_current_max_error_ah'] <= .03)
            results[group][name] = metrics
            ids = np.unique(np.linspace(0, len(voltage)-1, min(1800, len(voltage))).astype(int))
            status['cases'].append(dict(id=group+'/'+name, split=old['split'],
                time_s=trace['time'][ids].tolist(), measured_voltage_v=trace['voltage'][ids].tolist(),
                predicted_voltage_v=voltage[ids].tolist(), voltage_rmse_v=metrics['voltage_rmse_v']))
        status['stage'] = 'Source boundary replay: ' + group
        save(output / 'report.json', results)
        save(output / 'status.json', status)
        print(group, 'complete', flush=True)
    status['status'] = 'source boundary replay complete'
    save(output / 'status.json', status)
    candidate = copy.deepcopy(prior)
    candidate.update(retained_prior=str(prior_path), retained_prior_sha256=digest(prior_path),
        boundary_adapter='scripts.battery_models.turnigy', boundary_evidence=str(output/'report.json'),
        parameters_refitted=False)
    save(output / 'frozen-candidate.json', candidate)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('prior', 'previous_run', 'output'):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    replay(a.prior, a.previous_run, a.output)
