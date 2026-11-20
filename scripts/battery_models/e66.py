"""LG E66 electrical reference; source-conditioned SOC, original physical time.

The measured cell remains in its vehicle module. No HG2 thermal coefficients
are imported. A 40 C capacity denominator is separate from the test-temperature
OCV prior. Whole final protocols are gated before loading any observations.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.io import loadmat

from .characterization import SOC, capacity_ocv, first_counter_segment, fit, evaluate
from .sources import digest, save
from .splits import Policy

MODEL = 'lg-e66'


def finite_prefix(raw):
    fields = dict(time='Time', voltage='Voltage', current='Current', ah='Ah',
                  temperature_c='Battery_Temp_degC')
    data = {k: np.asarray(raw[v], dtype=float).reshape(-1) for k, v in fields.items()}
    if len({len(v) for v in data.values()}) != 1:
        raise ValueError('Mismatched E66 columns')
    finite = np.logical_and.reduce([np.isfinite(v) for v in data.values()])
    bad = np.flatnonzero(~finite)
    end = int(bad[0]) if len(bad) else len(finite)
    if end < 30:
        raise ValueError('Insufficient finite E66 prefix')
    data = {k: v[:end].copy() for k, v in data.items()}
    if np.any(np.diff(data['time']) < 0):
        raise ValueError('E66 clock moves backwards')
    data.update(nonfinite_suffix_rows_excluded=len(finite)-end,
                original_rows=len(finite), finite_prefix_rows=end)
    return first_counter_segment(data)


def read(path, policy):
    policy.allow_calibration_read(path)
    trace = finite_prefix(loadmat(path, simplify_cells=True)['meas'])
    trace.update(source=str(path), source_sha256=digest(path), current_interpolation='right_hold')
    return trace


def ocv_prior(trace, capacity):
    # Discharge half only. Do not stretch cold usable capacity to SOC=0.
    turn = int(np.argmin(trace['ah']))
    select = (np.arange(len(trace['time'])) <= turn) & (trace['current'] < -1.3) & (trace['current'] > -5.2)
    if select.sum() < 30:
        raise ValueError('Missing E66 C/20 OCV discharge')
    soc = 1 + trace['ah'][select]/capacity
    order = np.argsort(soc)
    return np.interp(SOC, soc[order], trace['voltage'][select][order]), [float(soc.min()), float(soc.max())]


def unique(paths):
    paths = list(paths)
    if len(paths) != 1:
        raise ValueError('Expected one documented E66 source: '+str(paths))
    return paths[0]


def run(source, split, output, prior_path):
    policy = Policy(split, source, MODEL)
    prior = json.loads(prior_path.read_text())
    if prior['model_id'] != MODEL:
        raise ValueError('E66 parameter seed must belong to E66')
    output.mkdir(parents=True, exist_ok=False)
    for name in ('e66.py', 'characterization.py', 'splits.py'):
        (output/name).write_text(Path(__file__).with_name(name).read_text())
    models, reports, curves = {}, {}, []
    status = dict(kind='electrical', model=MODEL, run=output.name, status='running', cases=[],
        stage='E66 C20/HPPC fit; module boundary retained',
        assessment='Source-conditioned electrical candidate; independent thermal model pending',
        holdout=f"{policy.document['counts']['final_validation']} whole protocols sealed")
    save(output/'status.json', status)
    root = source/'extracted/Cell Data/Characterization'
    for group in ('25degC', '10degC', '0degC', '-10degC', '-20degC', '40degC'):
        folder = root/group
        references = list(folder.rglob('*_C20Dis.mat'))
        # Publisher correction was measured AFTER the 25 C tests, not before.
        if group == '25degC':
            references = [p for p in references if 'Part 2' in str(p)]
        cap_path = unique(references)
        ocv_path = unique(folder.rglob('*_C20DisCh.mat'))
        pulse_path = unique(folder.rglob('*_HPPC.mat'))
        cap_trace = read(cap_path, policy)
        capacity, _ = capacity_ocv(cap_trace, 65.)
        ocv, support = ocv_prior(read(ocv_path, policy), capacity)
        pulse = read(pulse_path, policy)
        old = prior['temperature_groups'][group]
        coefficients = np.r_[np.asarray(old['ocv_v'])-ocv,old['r0_ohm'],old['r1_ohm']]
        model = fit(pulse, capacity, ocv,coefficients)
        model.update(capacity_axis='Measured 40 C C/20 capacity; source Ah conditional SOC',
            ocv_prior_measured_soc_range=support, ocv_monotonic=bool(np.all(np.diff(model['ocv_v']) >= 0)),
            sources=[dict(path=str(p), sha256=digest(p)) for p in (cap_path, ocv_path, pulse_path)],
            capacity_reference_after_test=(group == '25degC'))
        model['current_interpolation']='right_hold'
        models[group] = model
        reports[group] = {}
        for path in [pulse_path] + sorted(folder.rglob('*_Dis_0p5C.mat')):
            trace = pulse if path == pulse_path else read(path, policy)
            metrics, prediction = evaluate(model, trace)
            metrics.update(split=policy.role(path),
                nonfinite_suffix_rows_excluded=trace['nonfinite_suffix_rows_excluded'],
                finite_prefix_rows=trace['finite_prefix_rows'], original_rows=trace['original_rows'],
                measured_shell_temperature_range_c=[float(trace['temperature_c'].min()), float(trace['temperature_c'].max())])
            reports[group][path.name] = metrics
            take = np.unique(np.r_[np.arange(0, len(prediction), max(1, len(prediction)//1800)), len(prediction)-1])
            curves.append(dict(id=group+'/'+path.stem, split=metrics['split'],
                time_s=trace['time'][take].tolist(), measured_voltage_v=trace['voltage'][take].tolist(),
                predicted_voltage_v=prediction[take].tolist(), voltage_rmse_v=metrics['voltage_rmse_v']))
        save(output/'report.json', reports)
        save(output/'parameters.partial.json', models)
        status.update(cases=curves, stage='E66 electrical: '+group, evaluations=len(models))
        save(output/'status.json', status)
        print(group, 'capacity', capacity, 'tau', model['tau_s'],
              'RMSE', [r['voltage_rmse_v'] for r in reports[group].values()], flush=True)
    profile = dict(model_id=MODEL, nominal_capacity_ah=65., temperature_groups=models,
        qualification='candidate', native_installed=False, final_validation_opened=False,
        retained_prior=str(prior_path),retained_prior_sha256=digest(prior_path),
        input_convention_evidence='data/development/electrical-input-convention-20261119-r1/report.json',
        source_manifest_sha256=digest(source/'source-manifest.json'),
        split_policy=dict(path=str(split), sha256=digest(split), counts=policy.document['counts']),
        limits=['Single low-mileage donor cell within actual module; not a fresh-cell population',
                '25 C capacity normalization uses publisher correction measured after characterization',
                'Temperature groups are conditional; no continuous electrothermal or aging feedback',
                'C20 OCV prior clamps outside observed SOC support; no cold low-SOC qualification',
                'Zero initial polarization and full initial SOC assumed; source Ah is not a closed SOC prediction',
                'Only HPPC and 0.5C checks processed; bundled drive protocols and module thermal replay pending',
                'First invalid source row ends a prefix; missing tails are never interpolated'])
    save(output/'frozen-candidate.json', profile)
    status.update(status='electrical first pass complete', assessment='Candidate; final protocols remain sealed')
    save(output/'status.json', status)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'split', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--prior',type=Path,required=True)
    args = parser.parse_args()
    run(args.source, args.split, args.output,args.prior)
