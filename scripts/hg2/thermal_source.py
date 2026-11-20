"""Joint normal-cycle heat-source identification on the physical HG2 cylinder.

The even-current term is sustained dissipative resistance, not the measured
10 ms resistance. The odd-current term is reversible heat I*T*dUoc/dT (positive
current charges). Both curves are shared across cells. Bath coefficients remain
fixture-specific. This is a conditioned identification, not native chemistry.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear, minimize

from .thermal_network import ThermalNetwork
from .thermal_series import EPOCH, digest, scores
from .thermal_status import case, publish

KNOTS = np.array([0., 10., 30., 50., 70., 100.])


def hats(soc):
    return np.stack([np.interp(soc, KNOTS, row) for row in np.eye(len(KNOTS))], axis=1)


def load_windows(folder):
    policy = json.loads((folder/'policy.json').read_text())
    cases = []
    for old in policy['cases']:
        c = dict(old, **dict(np.load(folder/(old['id']+'-input.npz'))))
        path = next(Path(p) for p in old['inputs'] if 'cell_log_age_' in p)
        start = old['absolute_start_timestamp_s']-EPOCH
        end = start+c['time_s'][-1]
        rows = []
        with path.open() as stream:
            for row in csv.DictReader(stream, delimiter=';'):
                t = float(row['timestamp_s'])
                if t > end:
                    break
                if t >= start:
                    rows.append([t-start, float(row['soc_est']), float(row['v_raw_V'])])
        raw = np.asarray(rows)
        if len(raw) != len(c['time_s']) or np.max(abs(raw[:, 0]-c['time_s'])) > 1e-6:
            raise ValueError('Source rows must align without resampling: '+c['id'])
        c.update(soc_percent=raw[:, 1], voltage_v=raw[:, 2])
        cases.append(c)
    return cases, policy


def sources(c, core_k=None):
    shape = hats(c['soc_percent'])
    # Independently measured pulse R ratio at 50% SOC; no fitted temperature scale.
    scale = np.exp(np.interp(c['bath_k']-273.15, [25., 40.], np.log([1., .01537341355/.01836024801])))
    temperature = c['bath_k'] if core_k is None else core_k
    return np.c_[shape*(c['current_a']**2*scale)[:, None],
                 shape*(c['current_a']*temperature*.001)[:, None]]


def electrical_fit(cases, fit_end_s):
    """Identify sustained voltage loss before observing temperature residuals.

    Common quasi-static OCV(SOC) + I*R(SOC). Fast current transitions are not
    quasi-static and are excluded by a fixed input-only derivative criterion.
    Publisher SOC uncertainty/hysteresis are reported, not fitted time shifts.
    """
    rows, observations = [], []
    for c in cases:
        t, current = c['time_s'], c['current_a']
        mask=(t>=3600)&(t<=fit_end_s)&(abs(current)>.5)&(abs(np.gradient(current,t))<.002)
        b=hats(c['soc_percent'])
        scale=np.exp(np.interp(c['bath_k']-273.15,[25.,40.],np.log([1.,.01537341355/.01836024801])))
        weight=1/np.sqrt(mask.sum())
        rows.append(np.c_[b,b*(current*scale)[:,None]][mask]*weight)
        observations.append(c['voltage_v'][mask]*weight)
    design=np.vstack(rows); measured=np.concatenate(observations)
    fit=lsq_linear(design,measured,bounds=(np.r_[np.full(6,2.5),np.full(6,.02065)],
                                        np.r_[np.full(6,4.3),np.full(6,.5)]),tol=1e-10)
    return dict(ocv_v=fit.x[:6].tolist(),resistance_ohm=fit.x[6:].tolist(),
                fit_rmse_v=float(np.sqrt(np.sum((design@fit.x-measured)**2)/len(cases))),
                scope='quasi-static shared electrical fit; not independent entropy measurement',
                limits='Uses publisher SOC estimates; charge/discharge hysteresis and short RC relaxation unresolved')


def run(source, output, frozen_path=None, fit_contact=False, electrical_losses=False, fit_end_h=4.):
    output.mkdir(parents=True, exist_ok=False)
    cases, policy = load_windows(source)
    prior = json.loads((source/'frozen-candidate.json').read_text())
    qualification = Path(prior['qualification'])
    mesh = json.loads((qualification/'base-cuda.json').read_text())
    if json.loads((qualification/'checks.json').read_text())['status'] != 'passed':
        raise ValueError('Qualified physical mesh required')
    train = [c for c in cases if c['split'] == 'fit']
    history = []
    seed = [prior['bath_h_w_per_m2_k'][str(g)] for g in (25, 40)]
    if fit_contact:
        seed.append(1.)
    best = [np.inf, None, None]
    regularization = .025
    bounds = (np.r_[np.full(6, .02065), np.full(6, -1.5)],
              np.r_[np.array([.5, .2, .1, .1, .1, .1]), np.full(6, 1.5)])
    voltage_fit = electrical_fit(train, fit_end_h*3600) if electrical_losses and frozen_path is None else None
    if voltage_fit:
        bounds[0][:6] = np.array(voltage_fit['resistance_ohm'])-1e-9
        bounds[1][:6] = np.array(voltage_fit['resistance_ohm'])+1e-9
        (output/'electrical-fit.json').write_text(json.dumps(voltage_fit,indent=2)+'\n')

    def evaluate(log_h):
        hs = dict(zip((25, 40), np.exp(log_h[:2])))
        contact = float(np.exp(log_h[2])) if fit_contact else 1.
        matrices, targets, cached = [], [], []
        for c in train:
            n = ThermalNetwork(mesh, bath_scale=hs[c['bath_target_c']]/100., contact_scale=contact)
            t, bath = c['time_s'], c['bath_k']
            base = n.replay_power(t, np.zeros(len(t)), bath, c['measured_k'][0])
            basis = sources(c)
            responses = np.stack([n.sensor(n.replay_power(t, b, np.zeros(len(t)), 0.)) for b in basis.T], axis=1)
            mask = (t >= 3600) & (t <= fit_end_h*3600)
            weight = 1/np.sqrt(mask.sum())
            matrices.append(responses[mask]*weight)
            targets.append((c['measured_k']-n.sensor(base))[mask]*weight)
            cached.append((c, n, base, basis))
        smooth = np.zeros((8, 12))
        for j in range(4):
            smooth[j, j:j+3] = np.array([1., -2., 1.])*10.
            smooth[j+4, j+6:j+9] = [1., -2., 1.]
        design = np.vstack(matrices+[regularization*smooth])
        target = np.r_[np.concatenate(targets), np.zeros(len(smooth))]
        solution = lsq_linear(design, target, bounds=bounds, tol=1e-9)
        error = design@solution.x-target
        objective = float(error@error)
        history.append(dict(evaluation=len(history)+1, h=hs, contact_scale=contact, objective=objective,
                            parameters=solution.x.tolist()))
        if objective < best[0]:
            best[:] = [objective, hs, solution.x, contact]
            displayed = []
            for c, n, base, basis in cached:
                p = n.replay_power(c['time_s'], basis@solution.x, c['bath_k'], c['measured_k'][0])
                displayed.append(case(n, c['time_s'], p, c['current_a'], c['bath_k'], c['id'],
                                      'FIT: shared SOC heat law, explicit steel shell; held-out cells sealed', c['measured_k']))
            publish(output, status='running', stage='Separate sustained losses and reversible cycle heat',
                    cases=displayed, assessment=f'Evaluation {len(history)}; fit objective {objective:.5g}; contact x{contact:.3g}; physical C/k unchanged.',
                    parameters=dict(bath_h=hs, contact_scale=contact))
        return objective

    if frozen_path is None:
        fit = minimize(evaluate, np.log(seed), method='Nelder-Mead',
                       bounds=np.log([[5., 500.], [5., 500.]]+([[.1, 100.]] if fit_contact else [])),
                       options=dict(maxiter=180 if fit_contact else 70, xatol=.002, fatol=1e-6,
                                    initial_simplex=np.r_[np.log(seed)[None,:],np.log(seed)+np.eye(len(seed))*.3]))
        _, hs, parameters, contact = best
        frozen = dict(status='conditioned cycle heat candidate; not native aging law',
                      qualification=str(qualification), bath_h_w_per_m2_k={str(k): v for k, v in hs.items()},
                      contents_contact_scale=contact,
                      soc_percent=KNOTS.tolist(), sustained_resistance_25c_ohm=parameters[:6].tolist(),
                      entropy_mv_per_k=parameters[6:].tolist(), source=str(source), source_sha256=digest(source/'frozen-candidate.json'),
                      converged=bool(fit.success), regularization=regularization,
                      fit_end_h=fit_end_h, electrical_fit=voltage_fit,
                      sign='I>0 charging; Q=I^2 R_sustained(SOC,T)+I*T*dUoc/dT',
                      temperature_scale='fixed independent pulse resistance ratio 25/40 C',
                      limits='SOC is publisher estimate; clipped at table ends. Reversible coefficient not independently measured. Not a native material promotion.')
    else:
        frozen = json.loads(frozen_path.read_text())
        parameters = np.r_[frozen['sustained_resistance_25c_ohm'], frozen['entropy_mv_per_k']]
        hs = {int(k): v for k, v in frozen['bath_h_w_per_m2_k'].items()}
        contact = frozen.get('contents_contact_scale', 1.)
        fit_end_h = frozen.get('fit_end_h', fit_end_h)
    (output/'frozen-candidate.json').write_text(json.dumps(frozen, indent=2)+'\n')
    displayed, results = [], {}
    for c in cases:
        n = ThermalNetwork(mesh, bath_scale=hs[c['bath_target_c']]/100., contact_scale=contact)
        basis = sources(c)
        p = n.replay_power(c['time_s'], basis@parameters, c['bath_k'], c['measured_k'][0])
        # Reversible heat uses calculated CORE temperature, never observed shell.
        for _ in range(5):
            basis = sources(c, n.face(p, 'HG2'))
            updated = n.replay_power(c['time_s'], basis@parameters, c['bath_k'], c['measured_k'][0])
            change = np.max(abs(updated-p)); p = updated
            if change < 1e-7:
                break
        if change >= 1e-5:
            raise ValueError('Core-temperature heat feedback failed to converge')
        qirr, qrev = basis[:, :6]@parameters[:6], basis[:, 6:]@parameters[6:]
        p, ledger = n.replay_power(c['time_s'], qirr+qrev, c['bath_k'], c['measured_k'][0], with_ledger=True)
        if np.max(abs(ledger['residual_j'])) > 1e-5 or np.any(qirr < 0):
            raise ValueError('Source replay violates thermal energy ledger')
        results[c['id']] = dict(split=c['split'], scores=scores(n, p, c, fit_end_h*3600),
            irreversible_heat_j=float(np.trapz(qirr, c['time_s'])),
            reversible_heat_j=float(np.trapz(qrev, c['time_s'])),
            thermal_ledger_max_residual_j=float(np.max(abs(ledger['residual_j']))),
            core_feedback_difference_k=float(change))
        np.savez_compressed(output/(c['id']+'-trajectory.npz'), predicted_k=p,
                            irreversible_w=qirr, reversible_w=qrev, **ledger)
        np.savez_compressed(output/(c['id']+'-input.npz'), **{k: c[k] for k in
            ('time_s','current_a','bath_k','measured_k','soc_percent','voltage_v')})
        displayed.append(case(n, c['time_s'], p, c['current_a'], c['bath_k'], c['id'],
                              c['split']+': physical shell, shared cycle heat law; no per-cell fitting', c['measured_k']))
    aggregate = {split: float(np.sqrt(np.mean([r['scores']['all_scored']['rmse_k']**2
                 for r in results.values() if r['split']==split]))) for split in {c['split'] for c in cases}}
    report = dict(cases=results, aggregate_rmse_k=aggregate, history=history,
                  thermal_screen_passed=all(r['scores']['all_scored']['rmse_k'] <= .5 and
                                           r['scores']['all_scored']['max_abs_k'] <= 1.5 for r in results.values()),
                  calibration_complete=False, native_source_qualified=False)
    (output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    (output/'policy.json').write_text(json.dumps(dict(policy, heat_source=frozen), indent=2)+'\n')
    provenance = {str(p): digest(p) for p in (Path(__file__), Path(__file__).with_name('thermal_network.py'),
                  source/'policy.json', source/'frozen-candidate.json', qualification/'base-cuda.json')}
    if frozen_path is not None:
        provenance[str(frozen_path)] = digest(frozen_path)
    (output/'source-hashes.json').write_text(json.dumps(provenance, indent=2)+'\n')
    publish(output, status='candidate evaluated', stage='Cycle heat: frozen parameters, independent cells checked',
            cases=displayed, assessment=f'RMSE K: {aggregate}; screen passed: {report["thermal_screen_passed"]}. Awaiting native source qualification.')
    print(json.dumps(dict(aggregate=aggregate, frozen=frozen, passed=report['thermal_screen_passed']), indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--frozen', type=Path)
    parser.add_argument('--fit-contact', action='store_true')
    parser.add_argument('--electrical-losses', action='store_true')
    parser.add_argument('--fit-end-h', type=float, default=4.)
    args = parser.parse_args()
    run(args.source, args.output, args.frozen, args.fit_contact, args.electrical_losses, args.fit_end_h)
