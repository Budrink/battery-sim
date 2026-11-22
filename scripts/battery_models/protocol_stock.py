"""Restricted protocol identification of the existing A/L/P aging law.

Sparse cycle summaries cannot identify recovery in physical seconds. Their
irreversible limit is fitted explicitly. Timestamped HG2 summaries can screen
slow recovery, conditional on interval-mean load, not resolve within-cycle SAG.
All integration uses the same kernel as NCR; no NCR coefficients are copied.
"""
import numpy as np
from scipy.optimize import least_squares


def parameters(p, reversible=False):
    """p: log(initial slope), log(feedback), log(d0), power, [logit(f),log(tau)]."""
    p = np.asarray(p, dtype=float)
    if len(p) != (6 if reversible else 4) or not np.isfinite(p).all():
        raise ValueError('Invalid protocol parameter vector')
    result = np.zeros(32)
    result[:3] = [p[0] + p[2], p[1], p[2]]
    result[4:6] = p[4:6] if reversible else [1000., 0.]
    result[22] = 2. if reversible else 0.
    result[23] = 1.
    result[31] = p[3]
    return result


def trajectory(simulator, p, case, reversible=False, tolerance=1e-8, subdivisions=1):
    t, dose = np.asarray(case['time']), np.asarray(case['dose'])
    if len(t) < 2 or len(dose) != len(t) or t[0] != 0 or dose[0] != 0:
        raise ValueError('Initial boundary must be explicit and zero-relative')
    if not isinstance(subdivisions, int) or subdivisions < 1:
        raise ValueError('Positive integer subdivisions required')
    dt = np.diff(t)
    dq = np.diff(dose)
    dt = np.repeat(dt / subdivisions, subdivisions)
    dq = np.repeat(dq / subdivisions, subdivisions)
    state = simulator.integrate(parameters(p, reversible), dt, dq, np.zeros_like(dt), tolerance)
    state = {k: v[::subdivisions] for k, v in state.items()}
    # Conditional usable-capacity observation; charge/energy is not refunded.
    return state['available'], state


def bounds(reversible, fresh_limit):
    lo = [-14., -14., -7., 1.]
    hi = [np.log(fresh_limit), 8., 1., 6.]
    if reversible:
        lo += [-4., np.log(1.)]
        hi += [4., np.log(500.)]
    return np.array(lo), np.array(hi)


def fit(simulator, cases, initial, *, reversible=False, subset='all', targets=None,
        fresh_limit=20., max_nfev=180, callback=None):
    lo, hi = bounds(reversible, fresh_limit)
    initial = np.clip(initial, lo + 1e-7, hi - 1e-7)
    count = 0
    best = np.inf

    def residual(p):
        nonlocal count, best
        values = []
        for c in cases:
            predicted, _ = trajectory(simulator, p, c, reversible)
            y = c['capacity'] / c['capacity'][0] if targets is None else targets[c['id']]
            index = np.arange(len(y))
            mask = index > 0
            if subset == 'selection':
                mask &= index % 3 != 2
            elif subset != 'all':
                raise ValueError('Unknown split')
            values.extend((predicted[mask] - y[mask]) / np.sqrt(mask.sum()))
        count += 1
        norm = float(np.dot(values, values))
        if norm < best:
            best = norm
            if callback is not None and count % 20 == 1:
                callback(p, count, norm)
        return np.asarray(values)

    result = least_squares(residual, initial, bounds=(lo, hi), max_nfev=max_nfev,
                           diff_step=1e-4, ftol=1e-7, xtol=1e-7, gtol=1e-7)
    return dict(parameters=result.x.tolist(), reversible=reversible,
                converged=bool(result.success), evaluations=result.nfev,
                message=str(result.message), objective=float(result.fun @ result.fun))


def missing_score(simulator, candidate, cases):
    scores = []
    for c in cases:
        q, _ = trajectory(simulator, candidate['parameters'], c, candidate['reversible'])
        mask = np.arange(len(q)) % 3 == 2
        if mask.any():
            scores.append(np.mean((q[mask] - c['capacity'][mask] / c['capacity'][0]) ** 2))
    return float(np.sqrt(np.mean(scores)))


def qualify(simulator, candidate, case):
    p, reversible = candidate['parameters'], candidate['reversible']
    first, stocks = trajectory(simulator, p, case, reversible)
    refined, _ = trajectory(simulator, p, case, reversible, 1e-10, 2)
    error = (first - refined) * case['capacity'][0]
    ledger = stocks['available'] + stocks['persistent'] + stocks['labile'] - 1
    maximum = float(max(abs(error)))
    return dict(max_refinement_ah=maximum, stock_residual=float(max(abs(ledger))),
                minimum_stock=float(min(min(v) for v in stocks.values())),
                passed=bool(maximum <= .001 and max(abs(ledger)) <= 1e-12))
