"""Constant-current observation of a passive electrical model, not a damage law.

Positive current charges. Kirchhoff: V = U(z) + I R0(z) + sum(vp),
Cj dvpj/dt = I - vpj/Rj, dz/dt = I/(3600 Q).
Q and initial state must be supplied independently of the capacity being scored.
The OCV table domain is a validity boundary, never an invented voltage cutoff.
RC states are exact; first-crossing search is bracketed at sample_s resolution.
This offline operator does not install a native constitutive law.
"""
import numpy as np
from scipy.optimize import brentq

from .polarization import ledger


def _primitive(x, knots, values):
    """Integral of the piecewise linear table from its first knot to x."""
    integral = np.r_[0., np.cumsum(np.diff(knots)*(values[:-1]+values[1:])/2)]
    k = min(int(np.searchsorted(knots, x, side='right'))-1, len(knots)-2)
    k = max(k, 0)
    dx = x-knots[k]
    return integral[k]+values[k]*dx+.5*dx*dx*(values[k+1]-values[k])/(knots[k+1]-knots[k])


def constant_current(model, current_a, duration_s, *, capacity_ah,
                     initial_soc=1., initial_polarization_v=None,
                     cutoff_v=None, sample_s=1.):
    """Run one CC/rest segment; return first cutoff or explicit domain exhaustion.

    Continue a subsequent segment with final_soc/final_polarization_v. Rest
    changes branch voltage/energy but never adds charge. Degradation is frozen
    during this short observation; its predicted state may supply Q, R and C.
    A finite search resolution must be qualified for the chosen circuit.
    """
    scalar = [current_a, duration_s, capacity_ah, initial_soc, sample_s]
    if not np.isfinite(scalar).all() or duration_s < 0 or capacity_ah <= 0 or sample_s <= 0:
        raise ValueError('Finite inputs, positive capacity and sample interval required')
    if cutoff_v is not None and (not np.isfinite(cutoff_v) or current_a == 0):
        raise ValueError('Finite cutoff and nonzero discharge/charge current required')
    z = np.asarray(model['soc'], dtype=float)
    ocv = np.asarray(model['ocv_v'], dtype=float)
    r0 = np.asarray(model['r0_ohm'], dtype=float)
    if z.ndim != 1 or len(z) < 2 or ocv.shape != z.shape or r0.shape != z.shape:
        raise ValueError('Synchronized OCV/resistance table required')
    if not all(np.isfinite(a).all() for a in (z, ocv, r0)) or np.any(np.diff(z) <= 0) or np.any(r0 < 0):
        raise ValueError('Finite ordered table and passive resistance required')
    if not z[0] <= initial_soc <= z[-1]:
        raise ValueError('Initial state outside characterized table')
    branches = model['rc_branches']
    resistances = np.array([b['resistance_ohm'] for b in branches], dtype=float)
    taus = np.array([b['tau_s'] for b in branches], dtype=float)
    caps = np.array([b['capacitance_f'] for b in branches], dtype=float)
    if not all(np.isfinite(a).all() and np.all(a > 0) for a in (resistances, taus, caps)):
        raise ValueError('Positive finite RC parameters required')
    if not np.allclose(caps*resistances, taus, rtol=1e-12, atol=0):
        raise ValueError('Inconsistent RC parameters')
    vp0 = np.zeros(len(branches)) if initial_polarization_v is None else np.asarray(initial_polarization_v, dtype=float)
    if vp0.shape != resistances.shape or not np.isfinite(vp0).all():
        raise ValueError('One finite initial voltage per branch required')

    rate = current_a/(3600*capacity_ah)
    domain_time = ((z[-1] if rate > 0 else z[0])-initial_soc)/rate if rate else np.inf
    end = min(duration_s, domain_time)
    event = 'model_domain_boundary' if domain_time <= duration_s else 'duration'

    def states(t):
        t = np.atleast_1d(t)
        soc = initial_soc+rate*t
        vp = (current_a*resistances+(vp0-current_a*resistances)*np.exp(-t[:, None]/taus))
        voltage = np.interp(soc, z, ocv)+current_a*np.interp(soc, z, r0)+vp.sum(axis=1)
        return soc, vp, voltage

    time = np.linspace(0., end, max(1, int(np.ceil(end/sample_s)))+1) if end else np.array([0.])
    if cutoff_v is not None:
        direction = 1 if current_a > 0 else -1
        excess = direction*(states(time)[2]-cutoff_v)
        crossings = np.flatnonzero(excess >= 0)
        if len(crossings):
            k = crossings[0]
            end = 0. if k == 0 else brentq(lambda t: float(states(t)[2][0]-cutoff_v), time[k-1], time[k], xtol=1e-10)
            event = 'voltage_cutoff'
            time = np.r_[time[time < end], end]
    soc, vp, voltage = states(time)
    branch_heat = branch_work = residual = 0.
    storage = float(np.sum(.5*caps*(vp[-1]**2-vp0**2)))
    if len(time) > 1:
        for j, branch in enumerate(branches):
            account = ledger(time, np.full_like(time, current_a), vp[:, j], resistances[j], taus[j])
            branch_heat += float(account['resistor_heat_j'].sum())
            branch_work += float(account['branch_work_j'].sum())
            residual = max(residual, float(np.max(abs(account['residual_j']))))
    source_work = 3600*capacity_ah*(_primitive(soc[-1], z, ocv)-_primitive(initial_soc, z, ocv))
    ohmic_heat = current_a*3600*capacity_ah*(_primitive(soc[-1], z, r0)-_primitive(initial_soc, z, r0))
    external_work = source_work+ohmic_heat+branch_work
    return dict(event=event, elapsed_s=float(end), signed_charge_ah=float(current_a*end/3600),
        delivered_ah=float(max(0., -current_a)*end/3600), final_soc=float(soc[-1]),
        final_polarization_v=vp[-1].tolist(), time_s=time, soc=soc, voltage_v=voltage,
        polarization_v=vp, ohmic_heat_j=float(ohmic_heat), branch_heat_j=branch_heat,
        branch_storage_change_j=storage, reversible_source_change_j=float(source_work),
        external_work_j=float(external_work), branch_max_interval_residual_j=residual,
        energy_residual_j=float(external_work-source_work-ohmic_heat-branch_heat-storage),
        capacity_interpretation='Q is the supplied model coordinate scale; not inferred physical remaining stock')
