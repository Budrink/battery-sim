"""Reduced charge diffusion with a monotone Nernst-like full-cell potential.

This is an effective two-volume model, not an identified electrode chemistry.
I>0 charges; Q is in Ah. Surface fraction f and bulk fraction 1-f conserve
charge exactly. Delta=z_surface-z_bulk obeys delta'=I/(3600 Q f)-delta/tau.
Terminal V=U(z_surface)+I R0+vp_fast. Rest cannot create charge.
"""
import numpy as np
from scipy.optimize import brentq

EPS = 1e-6


def potential(z, p):
    """U=a+b*z+c*log(z+eps)-d*log(1-z+eps); b,c,d positive."""
    z = np.asarray(z)
    if np.any(z < 0) or np.any(z > 1):
        raise ValueError('Occupancy outside physical domain')
    a, b, c, d = p
    if min(b, c, d) <= 0:
        raise ValueError('Positive differential chemical capacitance required')
    return a+b*z+c*np.log(z+EPS)-d*np.log(1-z+EPS)


def primitive(z, p):
    z = np.asarray(z); a, b, c, d = p
    return a*z+b*z*z/2+c*((z+EPS)*np.log(z+EPS)-(z+EPS))+d*((1-z+EPS)*np.log(1-z+EPS)-(1-z+EPS))


def initial_occupancy(voltage, p):
    if not potential(0., p) <= voltage <= potential(1., p):
        raise ValueError('Initial rest voltage outside potential domain')
    return brentq(lambda z: float(potential(z, p)-voltage), 0., 1., xtol=1e-14)


def trajectory(time, current, duration, initial_soc, capacity, fraction, tau, r0, rf, fast_tau=3.):
    """Exact CC then rest trajectory, with instantaneous external switch."""
    t = np.asarray(time, dtype=float)
    if capacity <= 0 or not 0 < fraction < 1 or tau <= 0 or min(r0, rf) < 0 or fast_tau <= 0:
        raise ValueError('Passive parameters required')
    if np.any(t < 0) or duration < 0 or not np.isfinite(t).all():
        raise ValueError('Finite nonnegative times required')
    on = np.minimum(t, duration); off = np.maximum(0., t-duration)
    q = current*on/3600
    mean = initial_soc+q/capacity
    delta = current*tau/(3600*capacity*fraction)*(-np.expm1(-on/tau))*np.exp(-off/tau)
    surface = mean+(1-fraction)*delta; bulk = mean-fraction*delta
    vp = current*rf*(-np.expm1(-on/fast_tau))*np.exp(-off/fast_tau)
    return dict(surface=surface, bulk=bulk, mean=mean, delta=delta, charge_ah=q,
                fast_voltage=vp, current=np.where(t <= duration, current, 0.))


def voltage(state, ocv, r0):
    return potential(state['surface'], ocv)+state['current']*r0+state['fast_voltage']


def driven_trajectory(time, current, initial_soc, capacity, fraction, tau, r0, rf):
    """Exact linear-current forcing on original source timestamps."""
    from .multi_rc import branch_current
    t=np.asarray(time);i=np.asarray(current)
    q=np.r_[0.,np.cumsum(np.diff(t)*(i[:-1]+i[1:]))/7200]
    trace=dict(time=t,current=i,current_interpolation='linear')
    delta=tau/(3600*capacity*fraction)*branch_current(trace,tau)
    mean=initial_soc+q/capacity
    return dict(surface=mean+(1-fraction)*delta,bulk=mean-fraction*delta,mean=mean,delta=delta,
                charge_ah=q,fast_voltage=rf*branch_current(trace,3.),current=i)


def cutoff(current, initial_soc, capacity, fraction, tau, r0, rf, ocv, threshold=2.5):
    """Monotone CC discharge from equilibrium: first cutoff or surface depletion."""
    if current >= 0:
        raise ValueError('Discharge required')
    def at(t): return trajectory([t], current, t, initial_soc, capacity, fraction, tau, r0, rf)
    limit = initial_soc*3600*capacity/(-current)
    domain = brentq(lambda t: float(at(t)['surface'][0]), 0., limit, xtol=1e-10)
    def value(t):
        state = at(t)
        # Only roundoff at the analytically found boundary, no state clipping.
        s = float(state['surface'][0])
        if s < 0 and s > -1e-12: s = 0.
        return float(potential(s, ocv)+current*r0+state['fast_voltage'][0]-threshold)
    if value(0.) <= 0: return dict(event='voltage_cutoff', seconds=0., capacity_ah=0.)
    if value(domain) > 0: return dict(event='surface_depleted', seconds=float(domain), capacity_ah=float(-current*domain/3600))
    time = brentq(value, 0., domain, xtol=1e-9)
    return dict(event='voltage_cutoff', seconds=float(time), capacity_ah=float(-current*time/3600))


def energy_account(current, duration, rest, initial_soc, capacity, fraction, tau, r0, rf, ocv):
    """Independent quadrature of terminal work, diffusion/ohmic/RC heat.

    Diffusion heat=J*(U_surface-U_bulk)>=0 for monotone U. Charge lost by
    surface is gained by bulk. Chemical energy is the integral of U dq;
    the fast RC stores C vp^2/2. No rest heat creates stored charge.
    """
    from scipy.integrate import quad_vec
    def state(t): return trajectory([t], current, duration, initial_soc, capacity, fraction, tau, r0, rf)
    def power(t):
        s=state(t); zs=s['surface'][0]; zb=s['bulk'][0]
        us=float(potential(zs,ocv)); ub=float(potential(zb,ocv)); i=s['current'][0]; vp=s['fast_voltage'][0]
        flux=3600*capacity*fraction*(1-fraction)*s['delta'][0]/tau
        return np.array([i*(us+i*r0+vp), i*i*r0, flux*(us-ub), vp*vp/rf if rf else 0.])
    work=np.zeros(4); quadrature=0.
    for a,b in ((0.,duration),(duration,duration+rest)):
        if b>a:
            value,error=quad_vec(power,a,b,epsabs=1e-7,epsrel=1e-10)
            work+=value;quadrature+=error
    last=state(duration+rest)
    chemical=3600*capacity*(fraction*primitive(last['surface'][0],ocv)+(1-fraction)*primitive(last['bulk'][0],ocv)-primitive(initial_soc,ocv))
    fast=.5*(3./rf)*last['fast_voltage'][0]**2 if rf else 0.
    return dict(external_work_j=float(work[0]),ohmic_heat_j=float(work[1]),diffusion_heat_j=float(work[2]),
        fast_heat_j=float(work[3]),chemical_change_j=float(chemical),fast_storage_change_j=float(fast),
        residual_j=float(work[0]-sum(work[1:])-chemical-fast),quadrature_error_j=float(quadrature))


def cutoff_batch(current, initial_soc, capacity, fraction, tau, r0, rf, ocv, threshold=2.5):
    """Vectorized monotone CC roots for calibration; same domain as cutoff.

    Keep the nonnegative side of the surface-depletion bracket. No extension
    of the physical potential outside its domain is used during root search.
    """
    i, z, q, tau, r0, rf = np.broadcast_arrays(current, initial_soc, capacity, tau, r0, rf)
    if (not all(np.all(np.isfinite(a)) for a in (i, z, q, tau, r0, rf))
            or np.any(i >= 0) or np.any((z < 0) | (z > 1))
            or np.any(q <= 0) or np.any(tau <= 0) or np.any(r0 < 0)
            or np.any(rf < 0) or not 0 < fraction < 1):
        raise ValueError('Finite passive discharge parameters required')
    def surface(t):
        return z+i*t/(3600*q)+(1-fraction)*i*tau/(3600*q*fraction)*(-np.expm1(-t/tau))
    lo = np.zeros_like(q); hi = z*3600*q/(-i)
    for _ in range(55):
        mid = (lo+hi)/2
        valid = surface(mid) >= 0
        lo = np.where(valid, mid, lo); hi = np.where(valid, hi, mid)
    domain = lo.copy()
    def value(t):
        return potential(surface(t), ocv)+i*r0+i*rf*(-np.expm1(-t/3.))-threshold
    immediate = value(np.zeros_like(q)) <= 0
    depleted = (value(domain) > 0) & ~immediate
    lo = np.zeros_like(q); hi = domain.copy()
    for _ in range(55):
        mid = (lo+hi)/2
        above = value(mid) > 0
        lo = np.where(above, mid, lo); hi = np.where(above, hi, mid)
    time = np.where(immediate, 0., np.where(depleted, domain, (lo+hi)/2))
    return dict(seconds=time, capacity_ah=-i*time/3600,
                event=np.where(depleted, 'surface_depleted', 'voltage_cutoff'))
