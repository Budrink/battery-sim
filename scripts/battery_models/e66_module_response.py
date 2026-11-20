"""Reduced E66 module response: two thermal stores and measured boundaries.

Fit ONLY the three constant-power-loss training experiments. This identifies
ratios of thermal/electrical coefficients, not absolute heat capacities or a
universal material law. The 1.2C protocol is a development check; fast charge
remains sealed. No source temperature is fed back after initialization.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares
from scipy.signal import lfilter

from .e66_module_audit import SURFACE
from .matlab_tables import read_tables
from .sources import digest, save
from .splits import Policy


def heat_driver(current, branches, convention):
    """Mean interval heat/R0 for passive RC branches; unchanged electrical fit.

    Each branch is (tau, Rbranch/R0). Initial polarization is zero. Eight-point
    Gaussian integration evaluates the exact linear/held-input RC trajectory.
    The ledger is normalized by R0, so its units are A^2 seconds.
    """
    start, end = current[:-1], current[1:]
    if convention == 'linear_square':
        slope = end-start
    elif convention == 'left_hold':
        slope = np.zeros_like(start)
    elif convention == 'right_hold':
        start = end; slope = np.zeros_like(start)
    else:
        raise ValueError(convention)
    square = start**2+start*slope+slope**2/3
    points, weights = np.polynomial.legendre.leggauss(8)
    points = (points+1)/2; weights = weights/2
    residual = 0.
    for tau, ratio in branches:
        decay = np.exp(-1/tau)
        force = start*(1-decay)+slope*(1-tau*(1-decay))
        final = lfilter([1.], [1., -decay], force)
        initial = np.r_[0., final[:-1]]
        heat = np.zeros_like(start); work = np.zeros_like(start)
        for when, weight in zip(points, weights):
            filtered = start+slope*(when-tau)+(initial-start+slope*tau)*np.exp(-when/tau)
            heat += weight*ratio*filtered**2
            work += weight*ratio*(start+slope*when)*filtered
        storage = .5*ratio*tau*(final**2-initial**2)
        residual = max(residual, float(abs(work-heat-storage).max()))
        square += heat
    return square, residual


def replay(parameters, data, convention='linear_square'):
    a, b, c, d, heat = parameters
    matrix = np.array([[-a, a], [b, -b-c-d]])
    forcing = np.array([[heat, 0., 0.], [0., c, d]])
    t = data['RecordingTime']
    if not np.all(np.diff(t) == 1.):
        raise ValueError('This source adapter requires the original 1s grid')
    plate = np.mean([data['CoolingPlate'+n] for n in ('1', '5', '7')], axis=0)
    measured = np.mean([data[k] for k in SURFACE], axis=0)
    current = data['AVL_Current']
    if '_heat' in data:
        square = data['_heat'][convention][0]
    else:
        square, _ = heat_driver(current, [], convention)
    # Exact per-interval solution for constant mean boundary and mean I^2.
    boundary = np.column_stack([square, (plate[:-1]+plate[1:])/2,
                               (data['Ambient'][:-1]+data['Ambient'][1:])/2])
    advance = expm(matrix)
    inject = np.linalg.solve(matrix, advance-np.eye(2))@forcing
    rates, vectors = np.linalg.eig(advance)
    if np.any(abs(rates) >= 1) or not np.isrealobj(rates):
        raise ValueError('Nonpassive thermal response')
    inverse = np.linalg.inv(vectors)
    initial = inverse@np.full(2, measured[0])
    source = boundary@inject.T@inverse.T
    modes = np.empty((len(t), 2)); modes[0] = initial
    for j in range(2):
        modes[1:, j] = lfilter([1.], [1., -rates[j]], source[:, j],
                               zi=[rates[j]*initial[j]])[0]
    states = modes@vectors.T
    # C_shell=1 is a reference scale, NOT a claim of one joule per kelvin.
    capacities = np.array([b/a, 1.])
    mean_states = np.linalg.solve(matrix, (states[1:]-states[:-1]).T-
                                   forcing@boundary.T).T
    heat_in = capacities[0]*heat*square
    boundary_out = c*(mean_states[:, 1]-boundary[:, 1])+d*(mean_states[:, 1]-boundary[:, 2])
    storage = np.diff(states, axis=0)@capacities
    residual = heat_in-boundary_out-storage
    return states, measured, plate, float(np.max(np.abs(residual)))


def run(source, split, output, electrical_profile=None):
    output.mkdir(parents=True, exist_ok=False)
    policy = Policy(split, source, 'lg-e66')
    for name in ('e66_module_response.py', 'matlab_tables.py', 'e66_module_audit.py', 'splits.py'):
        (output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    cases = []
    for row in policy.document['files']:
        if '/Module Data/' not in row['path'] or row['role'] == 'final_validation':
            continue
        path = source/row['path']; policy.allow_calibration_read(path)
        raw, _ = read_tables(path)
        finite = np.logical_and.reduce([np.isfinite(v) for v in raw.values()])
        # All ten sources have exactly one trailing invalid spreadsheet row.
        if not np.all(finite[:-1]) or finite[-1]:
            raise ValueError('Source invalid-row pattern needs separate review')
        data = {k: v[:-1] for k, v in raw.items()}
        if electrical_profile:
            profile = json.loads(electrical_profile.read_text())
            if profile['model_id'] != 'lg-e66':
                raise ValueError('E66 electrical seed required')
            warm = profile['parameters']['temperature_groups']['25degC']
            r0 = float(np.interp(.7, warm['soc'], warm['r0_ohm']))
            branches = [(b['tau_s'], b['resistance_ohm']/r0) for b in warm['rc_branches']]
            data['_heat'] = {mode: heat_driver(data['AVL_Current'], branches, mode)
                             for mode in ('linear_square', 'left_hold', 'right_hold')}
        role = 'fit' if row['role'] == 'fit' and 'CP_Loss' in path.name else 'development_check'
        cases.append(dict(path=path, data=data, role=role, source_role=row['role']))
    fit_cases = [c for c in cases if c['role'] == 'fit']
    if len(fit_cases) != 3:
        raise ValueError('Expected three unsealed CP training protocols')
    settings = dict(model_id='lg-e66', kind='fixture_response', final_module_files_opened=False,
        parameter_names=['core_to_surface_rate_s-1', 'surface_to_core_rate_s-1',
                         'surface_to_plate_rate_s-1', 'surface_to_ambient_rate_s-1',
                         'current_squared_core_gain_K_per_s_A2'],
        current_interpolation='linear_square', physical_time='Original RecordingTime; no shift',
        target='Arithmetic mean of nine cell4 surface thermocouples; individual spread retained',
        initialization='Core and surface equal first measured mean, no later observation feedback',
        scope='Measured cooling plate/ambient conditioned module response, no absolute heat-capacity identification',
        limits=['CP source Ah discrepancies prevent closed electrochemical qualification',
                'I squared heat is an effective CP approximation, not entropy/SOC-resolved chemistry',
                'Unknown masses and electrical heat scale prevent absolute material identification',
                'Module/cell geometry differs from HG2; no cylindrical parameters imported'],
        sources=[dict(path=str(c['path']), sha256=digest(c['path']), role=c['role'],
                      frozen_source_role=c['source_role'], excluded_invalid_suffix_rows=1) for c in cases])
    if electrical_profile:
        settings.update(electrical_profile=str(electrical_profile), electrical_profile_sha256=digest(electrical_profile),
            heat_model='Frozen 25C / 70% SOC R0 and passive RC resistance ratios; equal parallel cell currents',
            electrical_coefficients_refitted=False,
            normalized_rc_energy_residual_max=max(v[1] for c in cases for v in c['data']['_heat'].values()))
        settings['limits'][1] = 'Electrical heat frozen at 25C / 70% SOC, no entropy or temperature/SOC feedback'
        (output/'electrical-profile.json').write_bytes(electrical_profile.read_bytes())
    save(output/'fit-policy.json', settings)
    status = dict(kind='thermal', model='LG E66 6s2p module: reduced two-store response',
        run=output.name, status='running', stage='Three CP training protocols; measured boundaries',
        assessment='Fixture response only; absolute heat capacities not identified',
        holdout='1.2C CP and MCCC are development; final fast charge stays sealed',
        thermal_description='Pouch module: effective contents and measured cell4 surface; no HG2 cylinder coefficients',
        thermal_plot_title='E66 module: surface and measured cooling plate',
        measured_label='Mean of nine surface thermocouples', sensor_label='Calculated mean surface',
        core_label='Effective contents', bath_label='Measured mean cooling plate', cases=[])
    started = time.monotonic(); evaluations = 0

    def publish(parameters, final=False):
        curves, reports = [], []
        for case in cases if final else fit_cases:
            states, measured, plate, residual = replay(parameters, case['data'])
            error = states[:, 1]-measured
            metrics = dict(rmse_k=float(np.sqrt(np.mean(error**2))), max_abs_k=float(abs(error).max()),
                bias_k=float(np.mean(error)), surface_excursion_k=float(np.ptp(measured)),
                normalized_energy_residual_max=float(residual), source=str(case['path']), role=case['role'])
            reports.append(metrics)
            t = case['data']['RecordingTime']; take = np.unique(np.r_[np.arange(0, len(t), max(1, len(t)//1500)), len(t)-1])
            curves.append(dict(id=case['path'].stem, split=case['role'],
                description=f"{case['role']}; all-row RMS {metrics['rmse_k']:.3f} K; conditioned module response",
                time_s=t[take].tolist(), measured_c=measured[take].tolist(), predicted_c=states[take, 1].tolist(),
                core_c=states[take, 0].tolist(), bath_c=plate[take].tolist(),
                current_a=case['data']['AVL_Current'][take].tolist()))
            if final:
                sensitivity = {}
                for convention in ('left_hold', 'right_hold'):
                    other, _, _, _ = replay(parameters, case['data'], convention)
                    sensitivity[convention] = dict(rmse_k=float(np.sqrt(np.mean((other[:, 1]-measured)**2))),
                        max_difference_to_linear_k=float(np.abs(other[:, 1]-states[:, 1]).max()))
                metrics['input_sensitivity'] = sensitivity
                np.savez_compressed(output/(case['path'].stem+'-trajectory.npz'), time_s=t,
                                    measured_c=measured, states_c=states, plate_c=plate)
        status.update(cases=curves, parameters=dict(zip(settings['parameter_names'], parameters.tolist())),
                      wall_s=time.monotonic()-started, evaluations=evaluations)
        if final:
            status.update(status='candidate response complete')
            save(output/'report.json', reports)
        save(output/'status.json', status)

    last_publish = [0.]
    def objective(log_parameters):
        nonlocal evaluations
        parameters = np.exp(log_parameters); evaluations += 1
        errors = []
        for case in fit_cases:
            states, target, _, _ = replay(parameters, case['data'])
            # Fixed 10s target sampling; every 1s input remains in propagation.
            error = (states[:, 1]-target)[::10]
            errors.append(error/np.sqrt(len(error)))
        if time.monotonic()-last_publish[0] > 5:
            publish(parameters); last_publish[0] = time.monotonic()
        return np.concatenate(errors)

    seed = np.array([.003, .03, .003, .0003, 2e-6])
    lower = [1e-5, 1e-5, 1e-6, 1e-7, 1e-9]
    upper = [.5, .5, .5, .1, .001]
    solution = least_squares(objective, np.log(seed), bounds=(np.log(lower), np.log(upper)),
                             max_nfev=160, ftol=1e-8, xtol=1e-8, gtol=1e-8)
    parameters = np.exp(solution.x)
    publish(parameters, final=True)
    singular = np.linalg.svd(solution.jac, compute_uv=False)
    save(output/'candidate.json', dict(**settings, qualification='candidate', native_installed=False,
        parameters=dict(zip(settings['parameter_names'], parameters.tolist())),
        solver_success=bool(solution.success), solver_message=solution.message,
        log_parameter_jacobian_singular_values=singular.tolist(),
        active_bounds=solution.active_mask.tolist(), source_run=str(output)))
    print('Completed', solution.success, parameters.tolist(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'split', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--electrical-profile', type=Path)
    args = parser.parse_args()
    run(args.source, args.split, args.output, args.electrical_profile)
