"""Two passive RC relaxation scales with fixed physical capacitances.

This offline candidate retains the selected OCV and capacity exactly. Measured
shell temperature conditions positive R(SOC,T); it is not a core temperature
prediction. Training/check blocks alone fit the parameters; no final data.
"""
import copy

import numpy as np
from scipy.optimize import least_squares

from .characterization import hats
from .soc_polarization import R_SOC, resistance_basis, state
from .polarization import variable_resistance


def initial_branches(seed, reference):
    if 'temperature_rc_branches' in seed:
        branches = copy.deepcopy(seed['temperature_rc_branches'])
    else:
        resistance = seed.get('r1_reference_ohm', seed.get('r1_ohm'))
        if resistance is None:
            resistance = sum(b['resistance_ohm'] for b in seed['rc_branches'])
        cap = seed.get('polarization_capacitance_f')
        if cap is None:
            tau = seed.get('tau_s')
            if tau is None:
                tau = sum(b['resistance_ohm']*b['tau_s'] for b in seed['rc_branches'])/resistance
            cap = tau/resistance
        resistances = seed.get('r1_ohm_by_soc', [resistance]*len(R_SOC))
        alpha = seed.get('r1_alpha_per_k', .03)
        branches = [dict(r1_soc=R_SOC.tolist(), r1_ohm_by_soc=(np.asarray(resistances)/2).tolist(),
                         r1_alpha_per_k=alpha, capacitance_f=cap*factor)
                    for factor in (.2, 20.)]
    shift = reference-seed.get('temperature_reference_c', reference)
    for branch in branches:
        branch['r1_ohm_by_soc'] = (np.asarray(branch['r1_ohm_by_soc'])*
                                 np.exp(-branch['r1_alpha_per_k']*shift)).tolist()
    return branches


def solve(rows, seed):
    n = len(seed['ocv_v'])
    reference = float(np.median(rows[0]['trace']['temperature_c']))
    branches = initial_branches(seed, reference)
    if len(branches) != 2:
        raise ValueError('This family requires two branches')
    nonlinear = 'instantaneous_current_scale_a' in seed
    offset = n+1+int(nonlinear)
    block = len(R_SOC)+2
    alpha0 = seed.get('r0_alpha_per_k', .03)
    shift = reference-seed.get('temperature_reference_c', reference)
    prior = np.r_[np.asarray(seed['r0_ohm'])*np.exp(-alpha0*shift), alpha0,
                  [np.log(seed['instantaneous_current_scale_a'])] if nonlinear else [],
                  np.concatenate([np.r_[np.log(b['r1_ohm_by_soc']), b['r1_alpha_per_k'],
                                        np.log(b['capacitance_f'])] for b in branches])]
    low_branch = np.r_[np.full(len(R_SOC), np.log(1e-6)), 0., np.log(10.)]
    high_branch = np.r_[np.zeros(len(R_SOC)), .2, np.log(1e7)]
    lower = np.r_[np.full(n, 1e-6), 0., [np.log(.001)] if nonlinear else [], np.tile(low_branch, 2)]
    upper = np.r_[np.ones(n), .2, [np.log(1e5)] if nonlinear else [], np.tile(high_branch, 2)]
    prior = np.minimum(upper-1e-10, np.maximum(lower+1e-10, prior))
    penalty = np.zeros((n-1+2*(len(R_SOC)-1), len(prior)))
    penalty[:n-1, :n] = np.diff(np.eye(n), axis=0)
    for j in range(2):
        start = n-1+j*(len(R_SOC)-1)
        penalty[start:start+len(R_SOC)-1, offset+j*block:offset+j*block+len(R_SOC)] = .005*np.diff(np.eye(len(R_SOC)), axis=0)
    for row in rows:
        a = row['trace']; soc = 1+a['ah']/seed['c20_discharge_capacity_ah']
        row['basis'] = hats(soc)
        row['delta_t'] = a['temperature_c']-reference
        row['rbasis'] = np.c_[resistance_basis(soc), -row['delta_t']]
        row['target'] = a['voltage']-row['basis']@seed['ocv_v']

    def components(p, row):
        a = row['trace']; i = a['current']; b = row['basis']; d = row['delta_t']
        scale = np.exp(-p[n]*d)
        if nonlinear:
            current_scale = np.exp(p[n+1]); x = i/current_scale
            drive = current_scale*np.arcsinh(x)
            derivative = (b@p[:n])*scale*current_scale*(np.arcsinh(x)-x/np.sqrt(1+x*x))
        else:
            drive = i
        drop = (b@p[:n])*drive*scale
        parts = [b*(drive*scale)[:, None], (-d*drop)[:, None]]
        if nonlinear:
            parts.append(derivative[:, None])
        for j in range(2):
            v, jac = state(a['time'], i, row['rbasis'], p[offset+j*block:offset+(j+1)*block],
                           row['initial_current_a'], row['initial_elapsed_s'])
            drop = drop+v
            parts.append(jac)
        return drop, np.column_stack(parts)

    def fit(full, start):
        cache = {}
        def calculate(p):
            if 'p' in cache and np.array_equal(p, cache['p']):
                return cache['result']
            residual = [penalty@(p-prior), .001*(p-prior)]
            jacobian = [penalty, .001*np.eye(len(p))]
            for row in rows:
                mask = row['selected'] if full else row['selected'] & ~row['check']
                weight = np.sqrt(row['weight']/mask.sum())
                v, jac = components(p, row)
                residual.append(weight*(v-row['target'])[mask])
                jacobian.append(weight*jac[mask])
            result = np.concatenate(residual), np.vstack(jacobian)
            cache.update(p=p.copy(), result=result)
            return result
        result = least_squares(lambda p: calculate(p)[0], start, jac=lambda p: calculate(p)[1],
                               bounds=(lower, upper), x_scale='jac', max_nfev=200,
                               ftol=1e-8, xtol=1e-8, gtol=1e-8)
        if not result.success:
            raise ValueError('Temperature spectrum fit: '+result.message)
        return result.x, result.nfev

    p, train_steps = fit(False, prior)
    score = 0.
    for row in rows:
        mask = row['selected'] & row['check']
        v, _ = components(p, row)
        score += row['weight']*float(np.mean((v-row['target'])[mask]**2))
    p, full_steps = fit(True, p)
    model = copy.deepcopy(seed)
    for key in ('tau_s', 'r1_ohm', 'rc_branches', 'r1_soc', 'r1_ohm_by_soc',
                'r1_reference_ohm', 'r1_alpha_per_k', 'polarization_capacitance_f'):
        model.pop(key, None)
    model.update(electrical_model='temperature_dependent_rc_spectrum', temperature_reference_c=reference,
                 r0_ohm=p[:n].tolist(), r0_alpha_per_k=float(p[n]), current_interpolation='right_hold',
                 temperature_input='Measured shell; no autonomous core/thermal qualification',
                 ocv_policy='Retained seed OCV and capacity fixed; no target-derived SOC correction',
                 selection=dict(fit_block_rmse_v=float(np.sqrt(score)), training_nfev=train_steps,
                                full_nfev=full_steps, active_bound_parameters=int(np.sum(
                                    (abs(p-lower)<1e-5) | (abs(p-upper)<1e-5)))),
                 temperature_rc_branches=[dict(r1_soc=R_SOC.tolist(),
                     r1_ohm_by_soc=np.exp(p[offset+j*block:offset+j*block+len(R_SOC)]).tolist(),
                     r1_alpha_per_k=float(p[offset+j*block+len(R_SOC)]),
                     capacitance_f=float(np.exp(p[offset+(j+1)*block-1]))) for j in range(2)])
    if nonlinear:
        model['instantaneous_current_scale_a'] = float(np.exp(p[n+1]))
    return model


def evaluate(model, trace, initial_i=0., elapsed=0.):
    t = trace['time']; i = trace['current']; d = trace['temperature_c']-model['temperature_reference_c']
    soc = 1+trace['ah']/model['c20_discharge_capacity_ah']; b = hats(soc)
    current_scale = model.get('instantaneous_current_scale_a')
    drive = i if current_scale is None else current_scale*np.arcsinh(i/current_scale)
    drop = (b@model['r0_ohm'])*drive*np.exp(-model['r0_alpha_per_k']*d)
    prediction = b@model['ocv_v']+drop
    residual = heat = storage = work = 0.
    for branch in model['temperature_rc_branches']:
        r = np.exp(np.interp(soc, branch['r1_soc'], np.log(branch['r1_ohm_by_soc']))-
                   branch['r1_alpha_per_k']*d)
        c = branch['capacitance_f']
        initial_v = initial_i*r[0]*-np.expm1(-elapsed/(r[0]*c))
        account = variable_resistance(t, i, r[1:], c, initial_v, 'right_hold')
        prediction += account['voltage_v']
        residual = max(residual, float(abs(account['residual_j']).max()))
        heat += float(account['resistor_heat_j'].sum())
        storage += float(account['capacitor_energy_j'][-1]-account['capacitor_energy_j'][0])
        work += float(account['branch_work_j'].sum())
    error = prediction-trace['voltage']
    return dict(voltage_rmse_v=float(np.sqrt(np.mean(error**2))), voltage_max_abs_v=float(abs(error).max()),
                rc_max_interval_residual_j=residual, rc_resistor_heat_j=heat,
                rc_storage_change_j=storage, rc_work_j=work, soc_min=float(soc.min()), soc_max=float(soc.max()),
                soc_out_of_table_rows=int(np.sum((soc<0) | (soc>1))),
                instantaneous_heat_right_endpoint_j=float(np.sum(np.diff(t)*i[1:]*drop[1:])),
                current_interpolation='right_hold', temperature_input='measured shell'), prediction
