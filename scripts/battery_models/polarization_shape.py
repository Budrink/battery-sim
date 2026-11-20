"""Passive finite-charge polarization with a concave voltage/charge law.

State q=tau*j, dq/dt=I-j. V(q)=R*Iscale*asinh(j/Iscale).
Heat=V*j >=0; work=V*I; stored energy is the exact integral of V dq.
Large Iscale recovers linear RC. This is a candidate constitutive family,
not an assertion that thermal observations identify a particular mechanism.
"""
import numpy as np
from scipy.signal import lfilter


def basis(current, branches):
    start = current[:-1]; slope = np.diff(current)
    points, weights = np.polynomial.legendre.leggauss(8)
    points = (points+1)/2; weights = weights/2
    result = []
    for tau, resistance_ratio in branches:
        decay = np.exp(-1/tau)
        force = start*(1-decay)+slope*(1-tau*(1-decay))
        final = lfilter([1.], [1., -decay], force)
        initial = np.r_[0., final[:-1]]
        nodes = np.array([start+slope*(s-tau)+(initial-start+slope*tau)*np.exp(-s/tau) for s in points])
        result.append(dict(tau=tau, ratio=resistance_ratio, nodes=nodes, initial=initial, final=final))
    return dict(branches=result, current_nodes=start[None, :]+points[:, None]*slope[None, :], weights=weights)


def stored(j, tau, ratio, scale):
    x = j/scale
    # sqrt(1+x^2)-1 evaluated without cancellation for small x.
    return ratio*tau*scale**2*(x*np.arcsinh(x)-x*x/(np.sqrt(1+x*x)+1))


def evaluate(precomputed, scale, ledger=False):
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Positive finite polarization current scale required')
    weights = precomputed['weights']
    heat = np.zeros(precomputed['current_nodes'].shape[1]); residual = 0.
    work_sum = np.zeros_like(heat); storage_sum = np.zeros_like(heat)
    for b in precomputed['branches']:
        voltage = b['ratio']*scale*np.arcsinh(b['nodes']/scale)
        loss = weights@(voltage*b['nodes']); heat += loss
        if ledger:
            work = weights@(voltage*precomputed['current_nodes'])
            storage = stored(b['final'], b['tau'], b['ratio'], scale)-stored(b['initial'], b['tau'], b['ratio'], scale)
            residual = max(residual, float(abs(work-loss-storage).max()))
            work_sum += work; storage_sum += storage
    return heat, dict(residual_max=residual, work=work_sum, storage_change=storage_sum) if ledger else None
