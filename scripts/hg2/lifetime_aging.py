"""R1 + charge-aging identification from reconstructed physical core histories.

Capacity retention is the explicit healthy-inventory observation hypothesis.
This is conditional on measured thermal/electrical boundary histories, not an
independent lifetime simulation or a high-temperature chemistry calibration.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

from .model import load_cases
from .calibrate import atomic_json
from .thermal_series import digest


def exposure(folder,cases):
    energy=np.arange(0.,150001.,5000.)
    result=[]
    for c in cases:
        path=folder/(c['id']+'.npz')
        if not path.exists():continue
        data=np.load(path);time=data['absolute_timestamp_s'];temperature=data['core_k']
        valid=(c['time']>=time[0])&(c['time']<=time[-1])
        if not valid.all():raise ValueError('Capacity observations outside thermal history: '+c['id'])
        integrals=[]
        for ea in energy:
            rate=np.exp(ea/8.31446261815324*(1/298.15-1/temperature))
            integral=cumulative_trapezoid(rate,time,initial=0.)/86400.
            at=np.interp(c['time'],time,integral)
            integrals.append(at-at[0])
        # Explicit temporal holdout: latest 30% of each training cell lifetime.
        mask=(c['days']<=.7*c['days'][-1])&(c['days']>0)
        result.append(dict(c,exposure=PchipInterpolator(energy,np.asarray(integrals),axis=0),
                           train_mask=mask,temperature_source=str(path),temperature_sha256=digest(path)))
    return result


def run(series,thermal,output):
    output.mkdir(parents=True,exist_ok=False)
    _,all_cases=load_cases(series)
    state=dict(status='preparing',stage='Physical core histories: R1 and charge aging',cases=[],
        model='Native low-temperature R1 Arrhenius hazard + epsilon per positive nominal charge; capacity=healthy inventory hypothesis',
        holdout='Other cells/current and final 30% of time withheld',run=output.name,evaluations=0)
    atomic_json(output/'status.json',state)
    cases=exposure(thermal,all_cases)
    if len(cases)!=9:raise ValueError('All nine physical thermal histories required')
    fit=[c for c in cases if c['split']=='fit']
    def prediction(p,c):
        rate,ea,epsilon=np.exp(p[0]),p[1]*1000.,p[2]*.001
        return np.exp(-rate*c['exposure'](ea)-epsilon*c['nominal_charges'])
    def curves(p):
        curves=[]
        for c in cases:
            predicted=c['initial_capacity']*prediction(p,c)
            curves.append(dict(id=c['id'],split=c['split'],configuration=c['configuration'],
                days=c['days'].tolist(),nominal_charges=c['nominal_charges'].tolist(),
                measured=c['capacity'].tolist(),predicted=predicted.tolist(),
                error_ah=(predicted-c['capacity']).tolist(),
                capacity_rmse_ah=float(np.sqrt(np.mean((predicted[1:]-c['capacity'][1:])**2))),
                pulse_days=[],measured_mohm=[],predicted_mohm=[],measured_1s_mohm=[],resistance_rmse_mohm=0.))
        return curves
    history=[];best=[np.inf,None]
    def objective(p):
        values=np.concatenate([(prediction(p,c)[c['train_mask']]-
            c['capacity'][c['train_mask']]/c['initial_capacity'])/np.sqrt(c['train_mask'].sum()) for c in fit])
        objective=float(values@values);history.append(dict(parameters=p.tolist(),objective=objective))
        if objective<best[0]:
            best[:]=[objective,p.copy()]
            state.update(status='running',stage='Fit unchanged native R1 law using calculated core temperature',
                         evaluations=len(history),cases=[c for c in curves(p) if c['split']=='fit'],
                         capacity_fit_rmse_fraction=float(np.sqrt(objective/len(fit))))
            atomic_json(output/'status.json',state)
        return values
    for initial in ([np.log(.0001),30.,.2446243],[np.log(.001),5.,.5],[np.log(.00001),80.,.8]):
        least_squares(objective,initial,bounds=([np.log(1e-8),0.,0.],[np.log(.1),150.,1.]),
                      x_scale='jac',max_nfev=250,ftol=1e-10,xtol=1e-10,gtol=1e-10)
    p=best[1]
    frozen=dict(status='conditional native-R1 candidate; not promoted',
        degradation_rate_at_298k_per_s=float(np.exp(p[0])/86400),degradation_activation_j_per_mol=float(p[1]*1000),
        charge_degradation_per_nominal_charge=float(p[2]*.001),loss_per_one_nominal_charge=float(-np.expm1(-p[2]*.001)),
        thermal_source=str(thermal),series=str(series),capacity_observation='C/C_initial = healthy inventory fraction',
        assumptions='Conditioned on measured surface and current; fresh cycle-heat source; no resistance-aging feedback or R2 fit')
    atomic_json(output/'frozen-candidate.json',frozen)
    reports={}
    for c in cases:
        error=prediction(p,c)-c['capacity']/c['initial_capacity']
        masks={'all':c['days']>0,'early':c['train_mask'],'later':~c['train_mask']&(c['days']>0)}
        reports[c['id']]=dict(split=c['split'],scores={k:dict(n=int(m.sum()),
            rmse_fraction=float(np.sqrt(np.mean(error[m]**2))),max_abs_fraction=float(np.max(abs(error[m]))))
            for k,m in masks.items() if m.any()})
    aggregate={role:float(np.sqrt(np.mean([r['scores']['all']['rmse_fraction']**2 for r in reports.values()
        if r['split']==role]))) for role in {c['split'] for c in cases}}
    passed=max(aggregate.values())<=.03 and max(r['scores']['all']['rmse_fraction'] for r in reports.values())<=.05
    atomic_json(output/'report.json',dict(cases=reports,aggregate_rmse_fraction=aggregate,screen_passed=passed,
                                        calibration_complete=False,history=history))
    state.update(status='native R1 screen complete',stage='Frozen R1: other cells and later times checked',
                 cases=curves(p),holdout='Unsealed after parameter freeze',parameters=frozen,
                 assessment=f'Capacity RMSE fractions: {aggregate}; screen passed: {passed}. Conditional core exposure; no high-T promotion.')
    atomic_json(output/'status.json',state)
    atomic_json(output/'provenance.json',dict(series_sha256=digest(series),
                source_hashes={str(p):digest(p) for p in (Path(__file__),thermal/'report.json')},
                cases=[{k:c[k] for k in ('id','temperature_source','temperature_sha256')} for c in cases]))
    print(json.dumps(dict(parameters=frozen,aggregate=aggregate,passed=passed),indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('series','thermal','output'):p.add_argument(name,type=Path)
    a=p.parse_args();run(a.series,a.thermal,a.output)
