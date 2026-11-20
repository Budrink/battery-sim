"""Joint CP/charge E66 response with finite polarization heat.

The electrical seed supplies the 3s/100s passive RC spectrum. A single positive
relative polarization gain is estimated for the module's warmer operating
domain. This remains an effective module response, not a replacement for the
cell voltage law. No held-out thermal outcomes enter the objective.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import least_squares

from .e66_module_response import heat_driver, replay
from .frozen_e66_module_validation import full_input
from .matlab_tables import read_tables
from .sources import digest, save
from .splits import Policy
from . import polarization_shape


def load_cases(source, split, electrical):
    policy = Policy(split, source, 'lg-e66')
    warm = electrical['parameters']['temperature_groups']['25degC']
    r0 = float(np.interp(.7, warm['soc'], warm['r0_ohm']))
    branches = [(r['tau_s'], r['resistance_ohm']/r0) for r in warm['rc_branches']]
    opened = set()
    for path in Path('data/model-registry/validation-plans').glob('*.access.json'):
        opened.update(json.loads(path.read_text()).get('files', []))
    cases = []
    for row in policy.document['files']:
        if '/Module Data/' not in row['path']:
            continue
        path = source/row['path']
        if row['role'] == 'final_validation':
            if row['path'] not in opened:
                continue
            if digest(path) != row['sha256']:
                raise ValueError('Previously opened source changed')
        else:
            policy.allow_calibration_read(path)
        data, excluded = full_input(read_tables(path)[0])
        base, _ = heat_driver(data['AVL_Current'], [], 'linear_square')
        total, residual = heat_driver(data['AVL_Current'], branches, 'linear_square')
        # CP + two complete, original-fit MCCC files. Entire 2C/0.5C/fast files
        # remain development tests, including their hot phases.
        fit = row['role'] == 'fit' and ('CP_Loss' in path.name or
              path.name in ('20240313_1.5C_Test (MCCC).mat', '20240314_1C_Test (MCCC).mat'))
        cases.append(dict(path=path, data=data, base=base, polarization=total-base,
            rc_residual=residual, role='fit' if fit else 'development_check',
            source_role=row['role'], excluded_rows=excluded,
            polarization_basis=polarization_shape.basis(data['AVL_Current'], branches)))
    if len([c for c in cases if c['role'] == 'fit']) != 5:
        raise ValueError('Expected three CP and two charge training cases')
    return cases


def simulate(parameters, case):
    physical = parameters[:5]
    gain = parameters[5]
    data = dict(case['data'])
    polarization = (polarization_shape.evaluate(case['polarization_basis'], parameters[6])[0]
                    if len(parameters) == 7 else case['polarization'])
    data['_heat'] = {'linear_square': (case['base']+gain*polarization, gain*case['rc_residual'])}
    return replay(physical, data)


def run(source, split, output, prior, electrical_profile, capacity_prior=True, capacity_ratio_min=10., nonlinear_polarization=False):
    output.mkdir(parents=True, exist_ok=False)
    for name in ('e66_module_joint.py', 'e66_module_response.py', 'e66_module_audit.py',
                 'frozen_e66_module_validation.py', 'matlab_tables.py', 'splits.py', 'sources.py', 'polarization_shape.py'):
        (output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    old = json.loads(prior.read_text())
    electrical = json.loads(electrical_profile.read_text())
    if old['model_id'] != 'lg-e66' or electrical['model_id'] != 'lg-e66':
        raise ValueError('E66 compatible priors required')
    (output/'prior.json').write_bytes(prior.read_bytes())
    (output/'electrical-profile.json').write_bytes(electrical_profile.read_bytes())
    policy = dict(model_id='lg-e66', qualification='candidate', native_installed=False,
        retained_prior=str(prior), retained_prior_sha256=digest(prior),
        electrical_profile=str(electrical_profile), electrical_profile_sha256=digest(electrical_profile),
        parameter_names=list(old['parameters'])[:5]+['module_polarization_heat_gain'],
        selection='Five complete CP/MCCC training protocols; remaining whole protocols development',
        objective='Equal experiment weight; each trace equally weights |I|>=60A and remaining time when both exist; fixed 10s target sampling, all 1s inputs',
        limits=['Module-specific coefficient ratios; absolute thermal capacity scale unidentified',
                'Positive RC gain is an effective warmer-module correction, not an installed universal cell law',
                'Constant 70%SOC/25C electrical spectrum seed; no claim of voltage or SOC qualification',
                'Already opened final module protocols remain development after this fit',
                'Each file initializes core/surface at first measured mean; split-file missing history not reconstructed'],
        independent_validation=False, initial_polarization='Zero per file, disclosed boundary assumption')
    save(output/'fit-policy.json', policy)
    if capacity_prior:
        policy['thermal_capacity_prior'] = f'Ccore/Csurface in [{capacity_ratio_min},100]; disclosed bulk/surface structural prior, not measured masses; no temperature clamp'
        save(output/'fit-policy.json', policy)
    if nonlinear_polarization:
        policy['parameter_names'].append('polarization_current_scale_module_a')
        policy['polarization_law'] = 'q=tau*j; dq/dt=I-j; V=R*Iscale*asinh(j/Iscale); heat=V*j; exact finite stored energy integral'
        policy['limits'].append('Concave polarization family is module thermal candidate only; cell-voltage consistency not yet qualified')
        save(output/'fit-policy.json', policy)
    cases = load_cases(source, split, electrical)
    save(output/'source-audit.json', [dict(path=str(c['path']), sha256=digest(c['path']),
        fit_role=c['role'], frozen_source_role=c['source_role'], excluded_rows=c['excluded_rows'],
        normalized_rc_residual=c['rc_residual']) for c in cases])
    fit_cases = [c for c in cases if c['role'] == 'fit']
    status = dict(kind='thermal', model='E66 module: joint CP and charge response', run=output.name,
        status='running', stage='Joint thermal response and positive polarization gain',
        assessment='Candidate; finite RC storage/heat; no temperature or time shifts',
        holdout='Whole 0.5C/2C/1.2C/fast-charge checks; previously viewed, not independent',
        thermal_description='Pouch module: two thermal stores; measured plate boundary; ohmic plus passive RC heat',
        thermal_plot_title='E66 joint response', measured_label='Mean of nine surface thermocouples',
        sensor_label='Calculated mean surface', core_label='Effective contents', bath_label='Measured cooling plate', cases=[])
    started = time.monotonic(); count = 0; last = [0.]

    def publish(parameters, final=False):
        reports, curves = [], []
        for case in cases if final else fit_cases:
            states, target, plate, ledger = simulate(parameters, case)
            error = states[:, 1]-target; t = case['data']['RecordingTime']
            active = abs(case['data']['AVL_Current']) >= 60
            metrics = dict(source=str(case['path']), role=case['role'], rmse_k=float(np.sqrt(np.mean(error**2))),
                max_abs_k=float(abs(error).max()), bias_k=float(np.mean(error)), normalized_energy_residual_max=ledger,
                active_rmse_k=float(np.sqrt(np.mean(error[active]**2))) if active.any() else None,
                observed_peak_c=float(target.max()), predicted_peak_c=float(states[:, 1].max()),
                peak_timing_error_s=float(t[np.argmax(states[:, 1])]-t[np.argmax(target)]))
            metrics.update(core_max_c=float(states[:, 0].max()), core_surface_difference_max_k=float(abs(states[:, 0]-states[:, 1]).max()))
            if final and nonlinear_polarization:
                _, rc_ledger = polarization_shape.evaluate(case['polarization_basis'], parameters[6], ledger=True)
                metrics['nonlinear_polarization_energy_residual_max'] = parameters[5]*rc_ledger['residual_max']
            reports.append(metrics)
            ids = np.unique(np.linspace(0, len(t)-1, min(len(t), 1800)).astype(int))
            curves.append(dict(id=case['path'].stem, split=case['role'],
                description=f"{case['role']}: RMS {metrics['rmse_k']:.3f}K / max {metrics['max_abs_k']:.3f}K",
                time_s=t[ids].tolist(), measured_c=target[ids].tolist(), predicted_c=states[ids, 1].tolist(),
                core_c=states[ids, 0].tolist(), bath_c=plate[ids].tolist(), current_a=case['data']['AVL_Current'][ids].tolist()))
            if final:
                np.savez_compressed(output/(case['path'].stem+'-trajectory.npz'), time_s=t, measured_c=target,
                                    states_c=states, plate_c=plate, current_a=case['data']['AVL_Current'])
        status.update(cases=curves, parameters=dict(zip(policy['parameter_names'], parameters.tolist())),
                      evaluations=count, wall_s=time.monotonic()-started)
        if final:
            status['status'] = 'joint response candidate complete'
            save(output/'report.json', reports)
        save(output/'status.json', status)

    def unpack(log_parameters):
        parameters = np.exp(log_parameters)
        if capacity_prior:
            exchange, ratio = parameters[:2]
            parameters[:2] = [exchange/(1+ratio), exchange*ratio/(1+ratio)]
        return parameters

    def objective(log_parameters):
        nonlocal count
        count += 1; parameters = unpack(log_parameters); residuals = []
        for case in fit_cases:
            states, target, _, _ = simulate(parameters, case)
            error = (states[:, 1]-target)[::10]
            active = abs(case['data']['AVL_Current'][::10]) >= 60
            masks = [m for m in (active, ~active) if m.any()]
            residuals.extend(error[m]/np.sqrt(len(masks)*m.sum()) for m in masks)
        if time.monotonic()-last[0] > 5:
            publish(parameters); last[0] = time.monotonic()
        return np.concatenate(residuals)

    seed = np.r_[list(old['parameters'].values())[:5], old['parameters'].get('module_polarization_heat_gain', .35)]
    lower = np.array([1e-5, 1e-5, 1e-6, 1e-7, 1e-9, .001])
    upper = np.array([.5, .5, .5, .1, .001, 3.])
    if capacity_prior:
        old_ratio = seed[1]/seed[0]; ratio = max(10., capacity_ratio_min)
        # Project the compatible response seed onto the bulk/surface prior,
        # preserving its common-temperature heating and cooling rates.
        total_scale = (1+ratio)/(1+old_ratio)
        seed[:2] = [seed[0]+seed[1], ratio]
        seed[2:4] *= total_scale
        seed[4] *= old_ratio*total_scale/ratio
        lower[:2] = [1e-4, capacity_ratio_min]; upper[:2] = [2., 100.]
    if nonlinear_polarization:
        seed = np.r_[seed, 300.]; lower = np.r_[lower, 10.]; upper = np.r_[upper, 1e5]
    solution = least_squares(objective, np.log(seed), bounds=(np.log(lower), np.log(upper)),
                             max_nfev=180, ftol=1e-8, xtol=1e-8, gtol=1e-8)
    parameters = unpack(solution.x); publish(parameters, final=True)
    save(output/'candidate.json', dict(**policy, parameters=dict(zip(policy['parameter_names'], parameters.tolist())),
        solver_success=bool(solution.success), solver_message=solution.message, active_bounds=solution.active_mask.tolist(),
        log_parameter_jacobian_singular_values=np.linalg.svd(solution.jac, compute_uv=False).tolist(), source_run=str(output)))
    print('Completed', solution.success, parameters.tolist(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'split', 'output', 'prior', 'electrical_profile'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--capacity-prior', action='store_true', help='Compatibility option; physical capacity prior is now the default')
    parser.add_argument('--unconstrained-diagnostic', action='store_true', help='Explicit nonphysical identifiability diagnostic only')
    parser.add_argument('--capacity-ratio-min', type=float, default=10.)
    parser.add_argument('--nonlinear-polarization', action='store_true')
    args = parser.parse_args()
    run(args.source, args.split, args.output, args.prior, args.electrical_profile, not args.unconstrained_diagnostic, args.capacity_ratio_min, args.nonlinear_polarization)
