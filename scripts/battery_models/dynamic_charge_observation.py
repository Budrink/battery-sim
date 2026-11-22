"""Shared conditional observation for temperature-dependent charge transport."""
import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit,logit

from .charge_diffusion import initial_occupancy
from .thermal_charge_diffusion import voltage,conditional_cutoff
from .ncr_diffusion_fit import residual
from .bounded_difference import jacobian


def temperature_components(electrical, cell):
    """Select the explicitly frozen activation law, keeping fresh fits intact.

    ``shared`` scales both fresh and aging transport with the independently
    characterized activation. It adds no stock or fitted coefficient. Legacy
    profiles retain their temperature-independent age excess.
    """
    law=electrical.get('age_temperature_law','fresh-only')
    if law not in ('fresh-only','shared'):
        raise ValueError('Unknown aging transport temperature law')
    if not electrical.get('additive_age_transport') or law=='shared':
        return None,None
    fresh=electrical['cells'][cell]
    return fresh['tau_25_s'],fresh['r_25_ohm']


def state_parameters(row,coordinates,electrical):
    common=electrical['common'];q,log_tau,log_r=coordinates[:3]
    parameters=dict(capacity=float(q),fraction=common['surface_fraction'],tau_25=float(np.exp(log_tau)),
        theta_tau=electrical['theta_tau'],fast_r=common['fast_r_ohm'],
        initial_soc=initial_occupancy(row['initial_v'],common['ocv_parameters']))
    if electrical.get('slow_ratio') is not None:
        parameters.update(slow_ratio=float(np.exp(coordinates[3])) if len(coordinates)>3 else electrical['slow_ratio'],deep_fraction=electrical['deep_fraction'])
    fresh_tau,_=temperature_components(electrical,row['cell'])
    if fresh_tau is not None:parameters['fresh_tau_25']=fresh_tau
    return parameters,float(np.exp(log_r))


def predict(circuit,row,coordinates,electrical):
    parameters,resistance=state_parameters(row,coordinates,electrical)
    method=circuit.three_volume if 'slow_ratio' in parameters else circuit.trajectory
    full=method(row['full_time'],row['full_current'],row['full_temperature'],**parameters)
    selected={k:v[row['selected']] for k,v in full.items() if k!='fractions'}
    _,fresh=temperature_components(electrical,row['cell'])
    volts=voltage(selected,row['full_current'][row['selected']],row['full_temperature'][row['selected']],
        electrical['common']['ocv_parameters'],resistance,electrical['theta_r'],optimizer_extension=True,fresh_r_25=fresh)
    violation=np.array([value for key in ('surface','bulk','deep') if key in full
                       for value in (min(0.,min(full[key])),max(0.,max(full[key])-1))])
    return volts,violation,full


def discharge(circuit,row,coordinates,electrical):
    parameters,resistance=state_parameters(row,coordinates,electrical)
    _,fresh=temperature_components(electrical,row['cell'])
    return conditional_cutoff(circuit,row['full_time'],row['full_current'],row['full_temperature'],
        row['duration_s'],parameters,electrical['common']['ocv_parameters'],resistance,electrical['theta_r'],
        fresh_r_25=fresh)


def characterize(circuit,rows,electrical,*,capacity_upper=3.5,seed=None,fit_spectrum=False,cutoff_weight=0.):
    """One stock and transport pair for supplied first-repeat observations.

    A fresh initial block can contain all five temperatures; an aged reference
    uses one first repeat. Later characterization coordinates are targets only,
    never per-cell age-law coefficients.
    """
    if not rows or any(r['repeat']!=0 for r in rows):raise ValueError('Only first repeats may characterize transport')
    minimum=0.
    for row in rows:
        z=initial_occupancy(row['initial_v'],electrical['common']['ocv_parameters'])
        consumed=-np.min(np.r_[0.,np.cumsum(np.diff(row['full_time'])*(row['full_current'][:-1]+row['full_current'][1:]))/7200])
        minimum=max(minimum,float(consumed/z))
    if minimum>=capacity_upper:raise ValueError('Observed discharge exceeds characterization capacity bound')
    q,tau,r=(capacity_upper-.01,5.,.06) if seed is None else (seed[0],np.exp(seed[1]),np.exp(seed[2]))
    fraction=np.clip((q-minimum)/(capacity_upper-minimum),.001,.999)
    start=np.array([logit(fraction),np.log(tau),np.log(r)])
    lower=np.array([-16.,np.log(.01),np.log(.005)])
    upper=np.array([16.,np.log(1e4),np.log(.5)])
    if electrical.get('additive_age_transport'):
        initial=electrical['cells'][rows[0]['cell']]
        lower[1:]=np.log([initial['tau_25_s'],initial['r_25_ohm']])+1e-12
        start[1:]=np.maximum(start[1:],lower[1:]+1e-8)
    if fit_spectrum:
        if electrical.get('slow_ratio') is None:raise ValueError('Three-volume circuit required')
        start=np.r_[start,seed[3] if seed is not None and len(seed)>3 else np.log(electrical['slow_ratio'])]
        lower=np.r_[lower,0.];upper=np.r_[upper,np.log(1e6)]

    def unpack(x):return np.r_[minimum+(capacity_upper-minimum)*expit(x[0]),x[1:]]
    def objective(x):
        pieces=[]
        for row in rows:
            volts,bad,_=predict(circuit,row,unpack(x),electrical)
            pieces.extend(residual(row,volts,bad))
            if cutoff_weight:
                # The observed terminal voltage is a boundary observation, not
                # just one point diluted among the entire CC/rest trajectory.
                end=np.flatnonzero(row['loaded'])[-1]
                pieces.append(cutoff_weight*(volts[end]-row['voltage'][end]))
        return pieces
    result=least_squares(objective,start,jac=jacobian(objective,lower,upper),bounds=(lower,upper),
        x_scale='jac',max_nfev=150,ftol=1e-7,xtol=1e-7,gtol=1e-8)
    coordinates=unpack(result.x);checks=[]
    for row in rows:
        volts,bad,state=predict(circuit,row,coordinates,electrical)
        if max(abs(bad))>1e-9:raise ValueError('Conditional characterization violates finite charge stocks')
        event=discharge(circuit,row,coordinates,electrical)
        if not event['valid_domain']:raise ValueError('Invalid own-cutoff stock')
        error=volts-row['voltage']
        checks.append(dict(test=row['test'],repeat=0,capacity_error_ah=event['capacity_ah']-row['capacity_ah'],
            loaded_rmse_v=float(np.sqrt(np.mean(error[row['loaded']]**2))),rest_rmse_v=float(np.sqrt(np.mean(error[row['rest']]**2))),
            max_domain_violation=float(max(abs(bad))),event=event))
    return dict(parameters=coordinates.tolist(),success=bool(result.success),nfev=result.nfev,
                message=result.message,cost=float(result.cost),capacity_upper_ah=capacity_upper,checks=checks)
