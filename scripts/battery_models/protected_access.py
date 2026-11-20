"""Research hypothesis: reversible blocking protects stock from destruction.

D is destroyed stock; B is blocked stock as a fraction of the INITIAL stock.
The existing reversible model instead reports X=B/(1-D). Keeping B explicit
prevents an irreversible reaction from silently consuming protected material.
No charge, energy, native chemistry, or thermal state is changed here.
"""
import math

import numpy as np
from scipy.integrate import solve_ivp

from .reversible_aging_pair import weighted_exposure


def interval(damage, blocked, duration, positive_rate, absolute_rate,
             a, b, d0, kappa, recovery_rate, tolerance=1e-9,damage_dependent=True):
    values=(damage, blocked, duration, positive_rate, absolute_rate,
            a, b, d0, kappa, recovery_rate)
    if not all(math.isfinite(v) and v >= 0 for v in values) or d0 == 0:
        raise ValueError('Nonnegative finite states/rates and positive d0 required')
    if damage+blocked > 1+1e-12:
        raise ValueError('Material stock exceeds one')
    if positive_rate == 0 and absolute_rate == 0:
        return damage, blocked*math.exp(-recovery_rate*duration)

    def rhs(_, state):
        d, block=state
        available=1-d-block
        destruction=(a/(d+d0)+b*d*d)*positive_rate*available
        blocking=kappa*(d if damage_dependent else 1.)*absolute_rate*available
        return destruction, blocking-recovery_rate*block

    for refinement in (1.,.01,.0001):
        sol=solve_ivp(rhs,(0.,duration),(damage,blocked),method='DOP853',
                      rtol=tolerance*refinement,atol=tolerance*refinement*.001)
        if not sol.success:
            raise ValueError('Coupled stock integration failed: '+sol.message)
        d,block=sol.y[:,-1]
        if d >= damage-1e-12 and block >= -1e-12 and d+block <= 1+1e-12:
            return float(d),float(block)
    raise ValueError('Coupled stock ledger failed; no state clipping allowed')


def simulate(p,case,reversible=True,subdivisions=1,damage_dependent=True):
    a,b,d0=np.exp(p[:3]);beta=float(p[3])
    kappa,tau=np.exp(p[4:6]) if reversible else (0.,1.)
    positive=weighted_exposure(case,beta)
    absolute=weighted_exposure(case,beta,True)
    dt=np.diff(case['edges'])
    if np.any(dt<=0):
        raise ValueError('Forward physical time required')
    d=np.zeros(len(dt)+1);blocked=np.zeros_like(d)
    for i,t in enumerate(dt):
        d[i+1],blocked[i+1]=interval(d[i],blocked[i],float(t),
            positive[i]/t,absolute[i]/t,a,b,d0,kappa,1/tau,1e-9/subdivisions,damage_dependent)
    healthy=1-d
    available=healthy-blocked
    x=np.divide(blocked,healthy,out=np.zeros_like(blocked),where=healthy>0)
    positions=case['positions']
    return dict(prediction=available[positions]/available[positions[0]],
        damage=d,blocked=x,blocked_stock=blocked,available=available,healthy=healthy,
        reference_damage=d[positions],reference_blocked=x[positions],
        absolute_weighted_dose=float(absolute.sum()))
