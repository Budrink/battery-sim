"""Conditional electrical observation of persistent/labile damage.

Temperature is an observed channel, not a simulated core temperature.
Neither recovery nor temperature creates charge. Q is the effective stock;
delivered capacity must still be calculated by the voltage-cutoff solver.
"""
import numpy as np


def coordinate(temperature_c):
    kelvin=np.asarray(temperature_c,dtype=float)+273.15
    if np.any(kelvin<=0) or not np.all(np.isfinite(kelvin)):
        raise ValueError('Finite positive absolute temperature required')
    return 298.15/kelvin-1.


def parameters(p,persistent,labile,*,initial_tau_s,initial_r_ohm,
               tau_reference_s,r_reference_ohm,temperature_c,initial_temperature_c,
               thermal_reference_coordinate=0.,initial_transport=True,
               thermal_transport=True,thermal_additive=True,shared_damage_transport=False,labile_resistance_coefficient=None):
    p=np.asarray(p,dtype=float)
    if p.ndim!=1 or len(p)<(15 if thermal_transport else 12):raise ValueError('Incomplete parameter layout')
    pp,ll=np.broadcast_arrays(np.asarray(persistent,dtype=float),np.asarray(labile,dtype=float))
    if not np.all(np.isfinite(p)) or np.any(~np.isfinite(pp+ll)) or np.any(pp<0) or np.any(ll<0) or np.any(pp+ll>1):
        raise ValueError('Invalid parameters or damage stocks')
    boundary=(initial_tau_s,initial_r_ohm,tau_reference_s,r_reference_ohm)
    if p[6]<=0 or not np.all(np.isfinite(boundary)) or min(boundary)<=0:
        raise ValueError('Positive stock and initial transport required')
    if np.any(p[9:12]<0) or (thermal_transport and np.any(p[13:15]<0)):
        raise ValueError('Negative age/thermal sensitivity is outside this family')
    if shared_damage_transport and not (thermal_additive and thermal_transport and initial_transport):
        raise ValueError('Shared age excess requires additive thermal transport and initial characterization')
    x=coordinate(temperature_c)-thermal_reference_coordinate if thermal_transport else 0.
    x0=coordinate(initial_temperature_c)-thermal_reference_coordinate if thermal_transport else 0.
    log_ratio=np.log(initial_tau_s/tau_reference_s)-(p[13]*x0 if thermal_transport else 0.) if initial_transport else 0.
    log_r_ratio=np.log(initial_r_ohm/r_reference_ohm) if initial_transport else 0.
    age_tau=p[9]*pp+p[10]*ll
    if labile_resistance_coefficient is None:age_r=p[11]*(pp+ll)
    else:
        if not np.isfinite(labile_resistance_coefficient) or labile_resistance_coefficient<0:raise ValueError('Invalid labile resistance sensitivity')
        age_r=p[11]*pp+labile_resistance_coefficient*ll
    lt=p[7]+log_ratio+age_tau;lr=p[8]+log_r_ratio+age_r
    if thermal_transport:
        if thermal_additive:
            if shared_damage_transport:
                lt=p[7]+np.log(np.exp(log_ratio+p[13]*x)+np.expm1(age_tau))
                lr=p[8]+np.log(np.exp(log_r_ratio+p[14]*(x-x0))+np.expm1(age_r))
            else:
                lt=p[7]+log_ratio+np.log(np.exp(p[13]*x)+np.expm1(age_tau))
                lr=p[8]+log_r_ratio-p[14]*x0+np.log(np.exp(p[14]*x)+np.expm1(age_r))
        else:
            lt+=p[13]*x;lr+=p[14]*(x-x0)
    q=p[6]*(1-pp)
    return np.stack(np.broadcast_arrays(q,lt,lr),axis=-1)


def from_frozen(frozen,persistent,labile,*,initial_tau_s,initial_r_ohm,temperature_c,initial_temperature_c):
    return parameters(frozen['parameters'],persistent,labile,
        initial_tau_s=initial_tau_s,initial_r_ohm=initial_r_ohm,
        tau_reference_s=frozen['tau_reference_s'],r_reference_ohm=frozen['r_reference_ohm'],
        temperature_c=temperature_c,initial_temperature_c=initial_temperature_c,
        thermal_reference_coordinate=frozen.get('thermal_reference_coordinate',0.),
        initial_transport=frozen.get('initial_transport',False),
        thermal_transport=frozen.get('thermal_transport',False),
        thermal_additive=frozen.get('thermal_additive',False),
        shared_damage_transport=frozen.get('shared_damage_transport',False),
        labile_resistance_coefficient=frozen.get('labile_resistance_coefficient'))
