"""Conditional cycling-law identification with damage-dependent accessibility.

No calendar or temperature offsets. A single damage stock slows initial loss
(passivation) and permits a later acceleration as damage accumulates. This is
a phenomenological candidate, not evidence of a unique microscopic mechanism.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import least_squares

from .model import load_cases
from .calibrate import atomic_json
from .thermal_series import digest


def charge_quadrature(c,folder):
    data=np.load(folder/(c['id']+'.npz'))
    t=data['absolute_timestamp_s'];current=np.maximum(data['current_a'],0.);temperature=data['core_k']
    interval=np.searchsorted(c['time'],t,side='right')-1
    valid=(interval>=0)&(interval<len(c['time'])-1)&(current>.001)
    index=interval[valid];i=current[valid];temp=temperature[valid]
    q=i*30./10800.
    log_i=np.log(i/3.);cold=(1/temp-1/298.15)/8.31446261815324*1000.
    # Fine 0.02 log-current / 0.1 K bins, weighted centroids; preserve total Q.
    keys=np.c_[index,np.floor(log_i/.02).astype(int),np.floor(temp/.1).astype(int)]
    unique,inverse=np.unique(keys,axis=0,return_inverse=True)
    weights=np.bincount(inverse,weights=q)
    li=np.bincount(inverse,weights=q*log_i)/weights
    co=np.bincount(inverse,weights=q*cold)/weights
    interval_id=unique[:,0]
    measured=np.diff(c['nominal_charges'])
    observed=np.bincount(index,weights=q,minlength=len(measured))
    if np.any(observed<=0):raise ValueError('Missing positive-current interval')
    correction=measured/observed
    weights*=correction[interval_id]
    time_valid=(interval>=0)&(interval<len(c['time'])-1)
    ti=interval[time_valid];tt=temperature[time_valid]
    tk,inv=np.unique(np.c_[ti,np.floor(tt/.1).astype(int)],axis=0,return_inverse=True)
    tw=np.bincount(inv)*30./86400.
    tc=np.bincount(inv,weights=(1/298.15-1/tt)/8.31446261815324*1000.)/np.bincount(inv)
    return dict(interval_id=interval_id,weights=weights,log_i=li,cold=co,
                calendar_id=tk[:,0],calendar_weight=tw,calendar_factor=tc,
                quadrature_charge_relative_error=float(np.max(abs(observed/measured-1))),
                raw=(index,q*correction[index],log_i,cold))


def exposure(quadrature,p,raw=False):
    if raw:
        index,weight,li,co=quadrature['raw']
    else:
        index,weight,li,co=(quadrature[k] for k in ('interval_id','weights','log_i','cold'))
    intervals=np.bincount(index,weights=weight*np.exp(p[3]*li+p[4]*co))
    if len(p)>5:
        intervals+=np.bincount(quadrature['calendar_id'],weights=quadrature['calendar_weight']*
                              np.exp(p[6]*quadrature['calendar_factor']))*p[5]/p[0]
    return np.r_[0.,np.cumsum(intervals)]


def damage(exposure_value,p,knee_power=2.):
    epsilon=p[0]*.001;passivation=p[1];acceleration=p[2]
    d=np.linspace(0.,.999,10001)
    accessibility=1/(1+passivation*d)+acceleration*(d/.3)**knee_power
    dose=cumulative_trapezoid(1/((1-d)*accessibility),d,initial=0.)
    return np.interp(epsilon*exposure_value,dose,d)


def run(series,thermal,output,calendar=False,full_fit=False,knee_power=2.):
    output.mkdir(parents=True,exist_ok=False)
    _,catalog=load_cases(series);cases=[]
    state=dict(status='preparing',stage='Damage-dependent charge-aging candidate',cases=[],evaluations=0,
        model='Conditioned core T; one healthy/degraded stock; small charge loss with passivation and damage acceleration',
        holdout='Other cells/current + last 30% of time sealed',run=output.name)
    atomic_json(output/'status.json',state)
    for c in catalog:
        if (thermal/(c['id']+'.npz')).exists():
            cases.append(dict(c,quadrature=charge_quadrature(c,thermal),
                              fit_mask=(c['days']>0)&(c['days']<=(1. if full_fit else .7)*c['days'][-1])))
    if len(cases)!=9:raise ValueError('All nine thermal histories required')
    fit=[c for c in cases if c['split']=='fit'];best=[np.inf,None];history=[]
    def predict(p,c):return 1-damage(exposure(c['quadrature'],p),p,knee_power)
    def curves(p,include_holdout=False):
        result=[]
        for c in cases:
            if c['split']!='fit' and not include_holdout:continue
            predicted=predict(p,c)*c['initial_capacity']
            result.append(dict(id=c['id'],split=c['split'],configuration=c['configuration'],days=c['days'].tolist(),
                nominal_charges=c['nominal_charges'].tolist(),measured=c['capacity'].tolist(),predicted=predicted.tolist(),
                error_ah=(predicted-c['capacity']).tolist(),capacity_rmse_ah=float(np.sqrt(np.mean((predicted[1:]-c['capacity'][1:])**2))),
                pulse_days=[],measured_mohm=[],predicted_mohm=[],measured_1s_mohm=[],resistance_rmse_mohm=0.))
        return result
    def objective(p):
        r=np.concatenate([(predict(p,c)[c['fit_mask']]-c['capacity'][c['fit_mask']]/c['initial_capacity'])/
                           np.sqrt(c['fit_mask'].sum()) for c in fit])
        score=float(r@r);history.append(dict(parameters=p.tolist(),objective=score))
        if score<best[0]:
            best[:]=[score,p.copy()]
            state.update(status='running',stage='Shared damage/accessibility law; physical core histories fixed',
                         evaluations=len(history),cases=curves(p),capacity_fit_rmse_fraction=float(np.sqrt(score/len(fit))))
            atomic_json(output/'status.json',state)
        return r
    if full_fit:state['holdout']='Other cells/current sealed. Full time range of fit cells; earlier temporal checks now training.'
    for initial in ([.5,1.,1.,.2,10.],[.9,10.,10.,.7,30.],[.7,30.,30.,1.,50.],[.5,0.,0.,0.,0.]):
        if calendar:initial+= [1.,10.]
        least_squares(objective,initial,bounds=([.00001,0.,0.,0.,0.]+([0.,0.] if calendar else []),
                                               [1.,100.,100.,2.,80.]+([20.,100.] if calendar else [])),
                      max_nfev=300,x_scale='jac',ftol=1e-9,xtol=1e-9,gtol=1e-9,diff_step=1e-4)
    p=best[1]
    frozen=dict(status='conditional cycling candidate; native law not installed',
        epsilon_at_3a_298k=float(p[0]*.001),passivation=float(p[1]),damage_acceleration=float(p[2]),
        charging_current_exponent=float(p[3]),cold_activation_j_per_mol=float(p[4]*1000.),
        damage_reference_fraction=.3,knee_power=knee_power,
        equation='dD/dt=(1-D)*epsilon*(Ipositive/Qnom)*(Ipositive/3A)^p*exp(Ecold/R*(1/Tcore-1/298.15))*(1/(1+a*D)+b*D^2)',
        source=str(thermal),series=str(series),scope='Cycling only, conditioned measured-surface/core history. No calendar or runaway extrapolation.')
    frozen.update(thermal_background_rate_at_298k_per_day=float(p[5]*.001) if calendar else 0.,
                  thermal_background_activation_j_per_mol=float(p[6]*1000.) if calendar else 0.,full_time_fit=full_fit)
    if calendar:
        frozen['equation']='dD/dt=(1-D)*(k_ref*Arrhenius(Tcore)+epsilon*Ipositive/Qnom*(Ipositive/3A)^p*exp(Ecold/R*(1/Tcore-1/298.15)))*(1/(1+a*D)+b*(D/0.3)^knee_power)'
        frozen['scope']='Conditioned cycling with thermal background; independent calendar controls still required; not runaway chemistry'
    atomic_json(output/'frozen-candidate.json',frozen)
    reports={}
    for c in cases:
        predicted=predict(p,c);error=predicted-c['capacity']/c['initial_capacity']
        fine=exposure(c['quadrature'],p,raw=True);binned=exposure(c['quadrature'],p)
        relative=float(np.max(abs(binned[1:]/fine[1:]-1.)))
        if relative>1e-3:raise ValueError('Exposure quadrature too coarse')
        later=~c['fit_mask']&(c['days']>0)
        reports[c['id']]=dict(split=c['split'],rmse_fraction=float(np.sqrt(np.mean(error[1:]**2))),
            later_rmse_fraction=float(np.sqrt(np.mean(error[later]**2))) if later.any() else None,
            quadrature_relative_error=relative,source_charge_integration_error=c['quadrature']['quadrature_charge_relative_error'])
    aggregate={role:float(np.sqrt(np.mean([r['rmse_fraction']**2 for r in reports.values() if r['split']==role])))
               for role in {c['split'] for c in cases}}
    passed=max(aggregate.values())<=.03 and max(r['rmse_fraction'] for r in reports.values())<=.05
    atomic_json(output/'report.json',dict(cases=reports,aggregate_rmse_fraction=aggregate,screen_passed=passed,
                                        calibration_complete=False,history=history))
    state.update(status='cycling candidate evaluated',stage='Frozen law checked on other cells/current and later times',
                 cases=curves(p,True),parameters=frozen,assessment=f'Capacity RMSE fractions {aggregate}; screen passed {passed}. Native implementation/qualification still required.')
    atomic_json(output/'status.json',state)
    atomic_json(output/'provenance.json',dict(source_sha256={str(path):digest(path) for path in (Path(__file__),series,thermal/'report.json')},
                    temperature_sources={c['id']:digest(thermal/(c['id']+'.npz')) for c in cases}))
    print(json.dumps(dict(parameters=frozen,aggregate=aggregate,passed=passed),indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('series','thermal','output'):p.add_argument(name,type=Path)
    p.add_argument('--calendar',action='store_true');p.add_argument('--full-fit',action='store_true')
    p.add_argument('--knee-power',type=float,default=2.)
    a=p.parse_args();run(a.series,a.thermal,a.output,a.calendar,a.full_fit,a.knee_power)
