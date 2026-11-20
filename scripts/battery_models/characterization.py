"""Model-specific electrical characterization, with frozen drive-cycle checks.

Fit C/20 + HPPC only; drive cycles never select parameters. A shared RC time
constant and SOC tables describe a fresh cell, not gas or runaway chemistry.
Publisher Ah drives SOC independently of voltage; terminal I/V energy and
charge-integration discrepancy are reported explicitly. No SOC resets/clips
are used to hide counter drift; table evaluation clamps and reports excursions.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.optimize import lsq_linear

from .sources import digest, save
from .splits import Policy

SOC = np.array([0., .025, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, 1.])


def load(path):
    raw = loadmat(path, simplify_cells=True)['meas']
    fields = {'time': 'Time', 'voltage': 'Voltage', 'current': 'Current',
              'ah': 'Ah', 'temperature_c': 'Battery_Temp_degC'}
    data = {k: np.asarray(raw[v], dtype=float).reshape(-1) for k, v in fields.items()}
    if len({len(a) for a in data.values()}) != 1 or not all(np.isfinite(a).all() for a in data.values()):
        raise ValueError('Nonfinite/mismatched raw columns: ' + str(path))
    dt = np.diff(data['time'])
    if np.any(dt < 0):
        raise ValueError('Source clock moves backwards: ' + str(path))
    duplicate = np.flatnonzero(dt == 0)
    identical = np.ones(len(duplicate),dtype=bool)
    for a in data.values():
        identical &= a[duplicate] == a[duplicate+1]
    # A source may log both sides of an instantaneous switch. Keep both:
    # dt=0 contributes no charge, heat or RC evolution. Remove exact copies only.
    keep = np.ones(len(data['time']),dtype=bool)
    keep[duplicate[identical]+1] = False
    data = {k: a[keep] for k, a in data.items()}
    data.update(source=str(path), source_sha256=digest(path), duplicate_rows_removed=int(identical.sum()),
                zero_duration_transitions_retained=int((~identical).sum()))
    return data


def hats(soc):
    return np.stack([np.interp(soc, SOC, row) for row in np.eye(len(SOC))], axis=1)


def first_counter_segment(trace):
    """Counter resets delimit subsequent recharge, not an SOC recovery jump.

    Use the first test segment only, chosen from current/time/counters. A
    terminal current record can omit the first interval; anchor the initial
    observed point and disclose the original counter, never fit an SOC offset.
    """
    dt=np.diff(trace['time']);current=trace['current']
    expected=dt*(current[:-1]+current[1:])/7200
    mismatch=abs(np.diff(trace['ah'])-expected)
    resets=np.flatnonzero(mismatch>np.maximum(.03,2*abs(expected)+.001))
    end=int(resets[0]+1) if len(resets) else len(current)
    result={k:(v[:end].copy() if isinstance(v,np.ndarray) else v) for k,v in trace.items()}
    result['counter_initial_ah']=float(result['ah'][0])
    result['counter_reset_cut_time_s']=float(trace['time'][end]) if end<len(current) else None
    result['ah']-=result['ah'][0]
    return result


def filtered_current(time, current_basis, tau, interpolation='linear'):
    """Exact RC update with an explicit source logging convention."""
    if interpolation not in ('linear', 'right_hold'):
        raise ValueError('Unknown current interpolation')
    result = np.zeros_like(current_basis)
    for k, dt in enumerate(np.diff(time)):
        if dt == 0:
            result[k+1] = result[k]
            continue
        x = dt/tau
        decay = np.exp(-x)
        if interpolation == 'right_hold':
            result[k+1] = decay*result[k] - np.expm1(-x)*current_basis[k+1]
            continue
        right = 1. + np.expm1(-x)/x
        left = -np.expm1(-x) - right
        result[k+1] = decay*result[k] + left*current_basis[k] + right*current_basis[k+1]
    return result


def capacity_ocv(trace, nominal_ah):
    mask = (trace['current'] < -.02*nominal_ah) & (trace['current'] > -.08*nominal_ah)
    index = np.flatnonzero(mask)
    if len(index) < 30:
        raise ValueError('Missing sustained C/20 discharge')
    # Initial counter can include a sub-sample at the beginning. Preserve it.
    q = -float(np.min(trace['ah'][index]))
    if not .3*nominal_ah < q < 1.3*nominal_ah:
        raise ValueError('Unexpected C/20 usable capacity')
    soc = 1. + trace['ah'][index]/q
    order = np.argsort(soc)
    ocv = np.interp(SOC, soc[order], trace['voltage'][index][order])
    return q, ocv


def design(trace, capacity, tau):
    soc = 1. + trace['ah']/capacity
    shape = hats(soc)
    current = trace['current'][:, None]*shape
    # One physical capacitor with fixed C=tau/R1. SOC dependence belongs to
    # R0/OCV; fitting a varying capacitance without its work term breaks energy.
    rc = filtered_current(trace['time'], trace['current'][:,None], tau, trace.get('current_interpolation','linear'))
    return np.c_[shape, current, rc], soc


def fit(trace, capacity, ocv, prior_coefficients=None):
    history = []
    choice = None
    # Input-only decimation: preserve current transitions and rest; bounded fit.
    time = trace['time']
    select = np.r_[True, np.floor(time[1:]/2) != np.floor(time[:-1]/2)]
    select |= np.r_[False, abs(np.diff(trace['current'])) > .2]
    index = np.flatnonzero(select)
    train = index[(np.floor(time[index]/300).astype(int) % 5) != 4]
    check = index[(np.floor(time[index]/300).astype(int) % 5) == 4]
    n = len(SOC)
    penalty = np.zeros((2*(n-1), 2*n+1))
    for group, weight in enumerate((.3, 1.)):
        penalty[group*(n-1):(group+1)*(n-1), group*n:(group+1)*n] = weight*np.diff(np.eye(n), axis=0)
    def solve(a, indices):
        target = trace['voltage'] - a[:, :n]@ocv
        aa = np.vstack([a[indices]/np.sqrt(len(indices)), penalty])
        yy = np.r_[target[indices]/np.sqrt(len(indices)), np.zeros(len(penalty))]
        if prior_coefficients is not None:
            # A new RC representation retains the old sustained R as the sum
            # of its two branches. A weak seed penalty permits measured data
            # to correct it; the frozen prior is scored separately below.
            aa = np.vstack([aa, .001*np.eye(2*n+1)])
            yy = np.r_[yy, .001*prior_coefficients]
        bounds = (np.r_[np.full(n, -.1), np.full(n+1, 1e-6)],
                  np.r_[np.full(n, .1), np.full(n+1, 1.)])
        result = lsq_linear(aa, yy, bounds=bounds, tol=1e-10, max_iter=200)
        if not result.success:
            raise RuntimeError('Electrical fit did not converge')
        return result.x
    for tau in (1., 3., 10., 30., 100., 300.):
        a, _ = design(trace, capacity, tau)
        p = solve(a, train)
        prediction = a@p+a[:, :n]@ocv
        score = float(np.sqrt(np.mean((prediction[check]-trace['voltage'][check])**2)))
        history.append(dict(tau_s=tau, heldout_hppc_block_rmse_v=score))
        if choice is None or score < choice[0]:
            choice = score, tau, a
    _, tau, a = choice
    p = solve(a, index)
    return dict(tau_s=tau, soc=SOC.tolist(), ocv_v=(ocv+p[:n]).tolist(),
                r0_ohm=p[n:2*n].tolist(), r1_ohm=float(p[-1]),
                polarization_capacitance_f=float(tau/p[-1]),
                c20_discharge_capacity_ah=capacity, selection=history,
                initial_rc_voltage_v=0., capacity_axis='C/20 usable capacity, not original rated aging denominator')


def evaluate(model, trace):
    a, soc = design(trace, model['c20_discharge_capacity_ah'], model['tau_s'])
    prediction = a@np.r_[model['ocv_v'], model['r0_ohm'], model['r1_ohm']]
    error = prediction-trace['voltage']
    t, i = trace['time'], trace['current']
    interpolation = trace.get('current_interpolation','linear')
    interval_i = i[1:] if interpolation == 'right_hold' else (i[:-1]+i[1:])/2
    signed_ah = np.r_[0., np.cumsum(np.diff(t)*interval_i/3600)]
    return dict(voltage_rmse_v=float(np.sqrt(np.mean(error**2))),
                voltage_bias_v=float(np.mean(error)), voltage_max_abs_v=float(np.max(abs(error))),
                soc_min=float(soc.min()), soc_max=float(soc.max()),
                soc_out_of_table_rows=int(np.sum((soc<0)|(soc>1))),
                counter_vs_current_max_error_ah=float(np.max(abs(signed_ah-(trace['ah']-trace['ah'][0])))),
                measured_terminal_work_j=float(np.trapz(i*trace['voltage'],t)),
                predicted_terminal_work_j=float(np.trapz(i*prediction,t)),
                counter_initial_ah=trace.get('counter_initial_ah',0.),
                counter_reset_cut_time_s=trace.get('counter_reset_cut_time_s'),
                zero_duration_transitions_retained=trace.get('zero_duration_transitions_retained',0),
                current_interpolation=interpolation, source_sha256=trace['source_sha256']), prediction


def run(source, output, model_id, nominal_ah, prior=None, split_policy=None,
        current_interpolation='linear', input_audit=None):
    if split_policy is None:
        raise ValueError('Freeze a whole-experiment split before fitting')
    if current_interpolation not in ('linear', 'right_hold'):
        raise ValueError('Unknown current interpolation')
    if current_interpolation != 'linear' and input_audit is None:
        raise ValueError('A source-input audit is required for a changed logging convention')
    policy=Policy(split_policy,source,model_id)
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((source/'source-manifest.json').read_text())
    if manifest['status'] != 'all files verified':
        raise ValueError('Wait for complete verified source before selecting cases')
    models = {}; reports = {}; curves = []; excluded=[]
    previous = json.loads(prior.read_text()) if prior else None
    if previous and previous['model_id'] != model_id:
        raise ValueError('A parameter seed cannot cross battery models')
    save(output/'source.json', dict(manifest_sha256=digest(source/'source-manifest.json'),
                                   source=str(source), code_sha256=digest(Path(__file__)),
                                   current_interpolation=current_interpolation,
                                   input_audit=str(input_audit) if input_audit else None,
                                   input_audit_sha256=digest(input_audit) if input_audit else None))
    (output/'source.py').write_text(Path(__file__).read_text())
    status = dict(run=output.name, kind='electrical', status='running', stage='Independent fresh-cell electrical characterization',
                  model=model_id, cases=[], assessment='C/20 + HPPC fit; development checks shown. Final validation unopened.',
                  holdout=f"{policy.document['counts']['final_validation']} whole experiments sealed for final validation")
    save(output/'status.json', status)
    for folder in sorted((source/'raw').iterdir()):
        if not folder.is_dir():
            continue
        hppc = sorted(folder.glob('*HPPC*.mat')); slow = sorted(folder.glob('*C20DisCh*.mat'))
        if not hppc or not slow:
            continue
        policy.allow_calibration_read(slow[0]);policy.allow_calibration_read(hppc[0])
        slow_trace = first_counter_segment(load(slow[0])); pulse_trace = first_counter_segment(load(hppc[0]))
        pulse_trace['current_interpolation'] = current_interpolation
        capacity, ocv = capacity_ocv(slow_trace, nominal_ah)
        prior_coefficients = None
        prior_model = None
        if previous and folder.name in ('25degC', '40degC'):
            heat = previous['electrical_heat']
            old_u = np.interp(SOC*100, heat['soc_percent'], heat['electrical_fit']['ocv_v'])
            old_r = np.interp(SOC*100, heat['soc_percent'], heat['sustained_resistance_25c_ohm'])
            scale = heat['resistance_temperature_scaling']['resistance_ratio'][folder.name == '40degC']
            old_r *= scale
            seed_r1=float(np.min(old_r)/2)
            prior_coefficients = np.r_[old_u-ocv, old_r-seed_r1, seed_r1]
            prior_model = dict(tau_s=1., c20_discharge_capacity_ah=capacity, ocv_v=old_u,
                               r0_ohm=old_r, r1_ohm=0.)
        model = fit(pulse_trace, capacity, ocv, prior_coefficients)
        model['current_interpolation'] = current_interpolation
        model.update(sources=[str(slow[0]),str(hppc[0])],
                     source_sha256=[slow_trace['source_sha256'],pulse_trace['source_sha256']])
        models[folder.name] = model
        report = {}
        tests = [hppc[0]] + sorted(p for p in folder.glob('*.mat') if any(
            k in p.name for k in ('UDDS', 'HWFET', 'LA92', 'US06', 'Mixed', 'Cap_1C', 'Dis_')))
        for path in tests:
            if policy.role(path)=='final_validation':
                continue
            policy.allow_calibration_read(path)
            try:
                trace = first_counter_segment(load(path))
                trace['current_interpolation'] = current_interpolation
            except ValueError as error:
                excluded.append(dict(source=str(path),source_sha256=digest(path),reason=str(error)))
                save(output/'excluded.json',excluded)
                continue
            metrics, predicted = evaluate(model,trace)
            if prior_model:
                metrics['frozen_hg2_v1_prior'] = evaluate(prior_model,trace)[0]
            metrics['split'] = 'fit_hppc' if path == hppc[0] else 'development_protocol_check'
            report[path.name] = metrics
            take = np.unique(np.r_[np.arange(0,len(predicted),max(1,len(predicted)//1800)),len(predicted)-1])
            curves.append(dict(id=folder.name+'/'+path.stem, split=metrics['split'], configuration={},
                time_s=trace['time'][take].tolist(), measured_voltage_v=trace['voltage'][take].tolist(),
                predicted_voltage_v=predicted[take].tolist(), voltage_rmse_v=metrics['voltage_rmse_v']))
        reports[folder.name] = report
        status.update(cases=curves, stage='Electrical characterization '+folder.name, evaluations=len(models))
        save(output/'status.json',status)
        save(output/'report.json',reports)
        print(folder.name, 'capacity',capacity, 'tau',model['tau_s'], 'tests',len(tests),flush=True)
    if not models:
        raise ValueError('No supported characterization folders')
    profile = dict(model_id=model_id, nominal_capacity_ah=nominal_ah, temperature_groups=models,
        model='V=OCV(SOC)+I*R0(SOC)+Vp; dVp/dt=(I*R1-Vp)/tau; Cpolar=tau/R1',
        sign='positive current charges', qualification='candidate', native_installed=False,
        source=str(source), source_manifest_sha256=digest(source/'source-manifest.json'),
        retained_prior=str(prior) if prior else None,
        retained_prior_sha256=digest(prior) if prior else None,
        split_policy=dict(path=str(split_policy),sha256=digest(split_policy),counts=policy.document['counts']),
        final_validation_opened=False,
        current_interpolation=current_interpolation,
        input_audit=str(input_audit) if input_audit else None,
        input_audit_sha256=digest(input_audit) if input_audit else None,
        excluded=excluded,
        limits=['Fresh single physical cell; protocol holdout is not another-cell validation',
                'C/20 capacity and publisher Ah define the SOC axis; not a closed SOC estimator',
                'No thermal geometry or oil-bath coefficient transfer between models',
                'RC resistor loss and capacitor energy must be separated before thermal installation'])
    save(output/'frozen-candidate.json',profile)
    status.update(status='electrical first-pass complete', assessment='Voltage response only; coupled thermal/native qualification pending')
    save(output/'status.json',status)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--model-id',required=True);p.add_argument('--nominal-ah',type=float,required=True)
    p.add_argument('--prior',type=Path)
    p.add_argument('--split-policy',type=Path,required=True)
    p.add_argument('--current-interpolation',choices=['linear','right_hold'],default='linear')
    p.add_argument('--input-audit',type=Path)
    a=p.parse_args();run(a.source,a.output,a.model_id,a.nominal_ah,a.prior,a.split_policy,
                        a.current_interpolation,a.input_audit)
