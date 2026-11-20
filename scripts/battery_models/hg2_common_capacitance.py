"""Warm HG2 fit with one physical polarization capacitance across temperature.

Shared U25/entropy; positive R0(SOC,T) and R1(T). Select time constants using
withheld blocks of the fit data only. Whole final experiments stay sealed.
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear

from scripts.hg2.thermal_source import load_windows
from .characterization import SOC, hats, filtered_current, first_counter_segment, load, evaluate
from .hg2_joint import window_trace, charge_audit
from .sources import save, digest
from .splits import Policy


def run(output,prior_path=None,input_audit=None):
    output.mkdir(parents=True, exist_ok=False)
    prior_path = prior_path or Path('data/calibration/model-hg2-joint-20261119-r1/frozen-candidate.json')
    selected_path = Path('examples/battery-models/lg-inr18650hg2-v1.json')
    wrapper = json.loads(prior_path.read_text());prior=wrapper.get('parameters',wrapper)
    if prior['model_id']!='lg-inr18650hg2':raise ValueError('HG2 prior required')
    current_law='right_hold' if input_audit else 'linear'
    save(output/'fit-policy.json',dict(prior=str(prior_path),prior_sha256=digest(prior_path),
        input_audit=str(input_audit) if input_audit else None,
        input_audit_sha256=digest(input_audit) if input_audit else None,
        source_current_laws={'McMaster':current_law,'KIT':'linear'},
        final_validation_opened=False,selection='Retain training families and tau grid; select by training blocks only'))
    for name in ('characterization.py','hg2_joint.py','splits.py','sources.py'):
        (output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    selected = json.loads(selected_path.read_text())
    (output/'source.py').write_text(Path(__file__).read_text())
    status = dict(kind='electrical', run=output.name, model=prior['model_id'], status='running',
                  stage='Common physical RC capacitance; fit-block selection', cases=[],
                  holdout='Final protocols sealed; previously viewed cases remain development')
    save(output/'status.json', status)
    policy = Policy(Path(prior['split_policy']['path']), Path(prior['source']), prior['model_id'])
    cases, _ = load_windows(Path('data/calibration/hg2-thermal-windows-20261119-r7'))
    groups = ('25degC', '40degC')
    n = len(SOC)
    cols = 3*n+1
    entropy = np.interp(SOC*100, selected['electrical_heat']['soc_percent'],
                        selected['electrical_heat']['entropy_mv_per_k'])*.001
    base_ocv = np.asarray(prior['temperature_groups'][groups[0]]['ocv_v'])
    seed_c = np.sqrt(np.prod([prior['temperature_groups'][g]['polarization_capacitance_f'] for g in groups]))
    initial = np.concatenate([np.zeros(n)]+[np.asarray(prior['temperature_groups'][g]['r0_ohm']) for g in groups]+[np.array([100/seed_c])])
    rows = []
    for j, group in enumerate(groups):
        m = prior['temperature_groups'][group]
        path = Path(m['sources'][1])
        policy.allow_calibration_read(path)
        trace = first_counter_segment(load(path))
        trace['current_interpolation']=current_law
        t = trace['time']
        mask = np.r_[True, np.floor(t[1:]/5) != np.floor(t[:-1]/5)] | np.r_[False, abs(np.diff(trace['current'])) > .2]
        rows.append(dict(id=group+'/HPPC', trace=trace, group=j, mask=mask, weight=.5))
        subset = [c for c in cases if c['split']=='fit' and str(c['bath_target_c'])+'degC'==group]
        for c in subset:
            trace = window_trace(c, m)
            t = trace['time']
            mask = (t>=3600)&(t<=18*3600)&(c['soc_percent']>=10)&(c['soc_percent']<=90)&(abs(np.gradient(trace['current'], t))<.002)
            rows.append(dict(id=c['id'], trace=trace, group=j, mask=mask, weight=.5/len(subset)))
    grids = ((60., 100., 160.), (30., 60., 100.))
    for row in rows:
        trace = row['trace']; j = row['group']
        m = prior['temperature_groups'][groups[j]]
        b = hats(1+trace['ah']/m['c20_discharge_capacity_ah'])
        a = np.zeros((len(b), cols)); a[:, :n] = b
        a[:, n+j*n:n+(j+1)*n] = b*trace['current'][:, None]
        row['a'] = a
        row['target'] = trace['voltage']-b@(base_ocv+entropy*(int(groups[j][:-4])-25))
        # Full input history retained for the RC state even at omitted targets.
        row['rc'] = {tau: tau/100*filtered_current(trace['time'], trace['current'][:, None], tau,trace.get('current_interpolation','linear'))[:, 0]
                     for tau in grids[j]}
        row['check'] = (np.floor(trace['time']/300).astype(int)%5)==4
    penalty = np.zeros((3*(n-1), cols))
    for j in range(3):
        penalty[j*(n-1):(j+1)*(n-1), j*n:(j+1)*n] = .2*np.diff(np.eye(n), axis=0)
    bounds = (np.r_[np.full(n, -.15), np.full(2*n, 1e-6), .005],
              np.r_[np.full(n, .15), np.full(2*n, .5), .2])

    def solve(taus, full=False):
        matrices = [.02*np.eye(cols), penalty]; targets = [.02*initial, np.zeros(len(penalty))]
        for row in rows:
            a = row['a']; a[:, -1] = row['rc'][taus[row['group']]]
            mask = row['mask'] if full else row['mask'] & ~row['check']
            w = np.sqrt(row['weight']/mask.sum())
            matrices.append(a[mask]*w); targets.append(row['target'][mask]*w)
        fit = lsq_linear(np.vstack(matrices), np.concatenate(targets), bounds=bounds, tol=1e-10, max_iter=200)
        if not fit.success:
            raise ValueError('Common-capacitance fit did not converge')
        error = 0.
        for row in rows:
            mask = row['mask'] & row['check']
            error += row['weight']*np.mean((row['a'][mask]@fit.x-row['target'][mask])**2)
        monotonic = np.min(np.diff(base_ocv+fit.x[:n]))>=0 and np.min(np.diff(base_ocv+fit.x[:n]+15*entropy))>=0
        return fit.x, float(np.sqrt(error/2)), bool(monotonic)

    history = []; best = None
    for tau25 in grids[0]:
        for tau40 in grids[1]:
            taus = (tau25, tau40)
            p, score, monotonic = solve(taus)
            entry = dict(tau_s=taus, fit_block_rmse_v=score, monotonic_ocv=monotonic, capacitance_f=float(100/p[-1]))
            history.append(entry); save(output/'fit-selection.json', history)
            print(entry, flush=True)
            if monotonic and (best is None or score<best[0]):
                best = (score, taus)
    if best is None:
        raise ValueError('All candidates failed monotonic OCV')
    p, _, monotonic = solve(best[1], full=True)
    if not monotonic:
        save(output/'rejected-parameters.json', p.tolist())
        raise ValueError('Full fit failed monotonic OCV')
    profile = copy.deepcopy(prior)
    capacitance = float(100/p[-1])
    for j, group in enumerate(groups):
        tau = best[1][j]
        profile['temperature_groups'][group].update(
            ocv_v=(base_ocv+p[:n]+entropy*(int(group[:-4])-25)).tolist(),
            r0_ohm=p[n+j*n:n+(j+1)*n].tolist(), r1_ohm=tau/capacitance,
            tau_s=tau, polarization_capacitance_f=capacitance,current_interpolation=current_law)
    profile.update(retained_prior=str(prior_path), retained_prior_sha256=digest(prior_path),
                   common_warm_capacitance_f=capacitance, qualification='candidate', native_installed=False,
                   final_validation_opened=False)
    profile['source_current_laws']={'McMaster':current_law,'KIT':'linear'}
    profile['limits'].append('Current reconstruction is source-specific, not a material law; KIT retains its own linear logged-input convention')
    profile['limits'] = [v for v in profile['limits'] if not v.startswith('Fixed-capacitance RC')]
    profile['limits'].append('One fixed warm RC capacitance; continuous thermal feedback requires a separate replay')
    profile['common_capacitance_fit'] = dict(grid_s=grids, training_ids=[r['id'] for r in rows],
        selection='Every fifth 300 s block from training records only; then refit all training targets',
        seed_capacitance_f=float(seed_c), entropy_source=str(selected_path), entropy_source_sha256=digest(selected_path))
    save(output/'frozen-candidate.json', profile)
    reports = {}; curves = []; audits = {}

    def score(label, trace, group, role):
        baseline_trace=dict(trace)
        if label.startswith('McMaster/'):
            baseline_trace['current_interpolation']=prior['temperature_groups'][group].get('current_interpolation','linear')
        old, _ = evaluate(prior['temperature_groups'][group], baseline_trace)
        new, pred = evaluate(profile['temperature_groups'][group], trace)
        reports[label] = dict(role=role, baseline_rmse_v=old['voltage_rmse_v'], candidate_rmse_v=new['voltage_rmse_v'])
        ids = np.unique(np.r_[np.arange(0, len(pred), max(1, len(pred)//1600)), len(pred)-1])
        curves.append(dict(id=label, split=role, time_s=trace['time'][ids].tolist(), measured_voltage_v=trace['voltage'][ids].tolist(),
                           predicted_voltage_v=pred[ids].tolist(), voltage_rmse_v=new['voltage_rmse_v']))

    for c in cases:
        group = str(c['bath_target_c'])+'degC'
        score('KIT/'+c['id'], window_trace(c, profile['temperature_groups'][group]), group, 'previously viewed; '+c['split'])
        audits[c['id']], _ = charge_audit(c)
    baseline_reports = json.loads(Path('data/calibration/model-electrical-hg2-20261119-r4/report.json').read_text())
    for group in groups:
        for name in baseline_reports[group]:
            path = Path(prior['source'])/'raw'/group/name
            policy.allow_calibration_read(path)
            trace=first_counter_segment(load(path));trace['current_interpolation']=current_law
            score('McMaster/'+group+'/'+name, trace, group,
                  'fit HPPC' if 'HPPC' in name else 'previously viewed development protocol')
    save(output/'report.json', reports); save(output/'charge-audit.json', audits)
    status.update(status='complete', stage='Warm common-capacitance candidate; no thermal refit', cases=curves,
                  assessment=f'Common C={capacitance:.1f} F; independent final protocols remain sealed')
    save(output/'status.json', status)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--prior',type=Path);parser.add_argument('--input-audit',type=Path)
    args=parser.parse_args();run(args.output,args.prior,args.input_audit)
