"""Characterize initial transport only, keeping the saved common circuit fixed."""
import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit, logit

from .charge_diffusion import initial_occupancy
from .ncr_diffusion_fit import predict, residual, score, tau_limit


def characterize(row, common, *, capacity_upper_ah=3.25):
    """Same first-repeat Q/tau/R characterization used by NCR diffusion r5.

    Q here is a nuisance characterization coordinate. Only initial tau/R
    enter the frozen aging model; no later observations are fitted.
    """
    ocv = common['ocv_parameters']
    if not np.isfinite(capacity_upper_ah) or capacity_upper_ah<=0:
        raise ValueError('Positive finite characterization capacity bound required')
    fraction = common['surface_fraction']
    z0 = initial_occupancy(row['initial_v'], ocv)
    time, current = row['full_time'], row['full_current']
    qmin = -float(np.min(np.r_[0., np.cumsum(np.diff(time)*(current[:-1]+current[1:]))/7200]))/z0
    if qmin >= capacity_upper_ah:
        raise ValueError('Initial observed charge exceeds permitted characterization stock')

    def unpack(x):
        q = qmin+(capacity_upper_ah-qmin)*expit(x[0])
        tau = tau_limit([row], ocv, q, fraction)*expit(x[1])
        return q, tau, np.exp(x[2])

    def objective(x):
        q, tau, resistance = unpack(x)
        voltage, _, _, bad = predict(row, ocv, q, fraction, tau, resistance, common['fast_r_ohm'])
        return residual(row, voltage, bad)

    q = np.clip(common['capacity_ah'], qmin+(capacity_upper_ah-qmin)*.001, capacity_upper_ah-(capacity_upper_ah-qmin)*.001)
    start = [logit((q-qmin)/(capacity_upper_ah-qmin)),
             logit(np.clip(common['tau_s']/tau_limit([row], ocv, q, fraction), .001, .999)),
             np.log(common['r0_ohm'])]
    result = least_squares(objective, start,
                           bounds=([-16., -16., np.log(.005)], [16., 16., np.log(.5)]),
                           max_nfev=250, x_scale='jac', ftol=1e-9, xtol=1e-9, gtol=1e-9)
    if not result.success:
        raise ValueError('Initial characterization did not converge')
    q, tau, resistance = unpack(result.x)
    check = score(row, ocv, q, fraction, tau, resistance, common['fast_r_ohm'])
    if not check['valid_domain']:
        raise ValueError('Initial characterization outside physical charge domain')
    return dict(tau_s=float(tau), r_ohm=float(resistance), nuisance_Q_ah=float(q),capacity_upper_ah=float(capacity_upper_ah),
                cost=float(result.cost), evaluations=result.nfev, check=check,
                scope='First reference first repeat only; common circuit and all aging coefficients frozen')
