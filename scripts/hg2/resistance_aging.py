"""HG2 resistance aging: conditioned capacity loss, separate 10 ms / 1 s laws."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
if __package__ == 'hg2':
    from battery_models.aging import resistance_ratio
else:
    from ..battery_models.aging import resistance_ratio
from .model import load_cases
from .analytic_aging import predict as capacity_predict
from .calibrate import atomic_json
from .stage_io import begin,publish,state


def design(c,degree,damage=None):
    # Strictly previous measured checkup, no future capacity interpolation.
    index=np.searchsorted(c['time'],c['pulse_time'],side='right')-1
    if damage is None:damage=np.maximum(0.,1-c['capacity'][index]/c['initial_capacity'])
    temp=1000*(1/(c['pulse_temperature_c']+273.15)-1/(c['initial_pulse_temperature_c']+273.15))
    return np.column_stack([*[damage**k for k in range(1,degree+1)],temp])


def fit(cases,degree,kind,seed,masks=None):
    source='resistance' if kind=='10ms' else 'resistance_1s'
    baseline='initial_resistance' if kind=='10ms' else 'initial_resistance_1s'
    a=[];y=[]
    for c in cases:
        m=np.ones(len(c['pulse_days']),dtype=bool) if masks is None else masks[c['id']]
        if not m.any():continue
        a.append(design(c,degree)[m]/np.sqrt(m.sum()))
        y.append(np.log(c[source][m]/c[baseline])/np.sqrt(m.sum()))
    a=np.concatenate(a);y=np.concatenate(y)
    # Seed first-order log-resistance slope from retained conductivity-ratio law.
    p=np.r_[1-seed['product_conductivity_ratio'],np.zeros(degree-1),1.]
    result=least_squares(lambda x:a@x-y,p,bounds=(np.zeros(degree+1),np.r_[np.full(degree,100.),30.]),jac=lambda x:a)
    return dict(degree=degree,parameters=result.x.tolist(),kind=kind)


def predict(model,c,damage=None):
    baseline=c['initial_resistance'] if model['kind']=='10ms' else c['initial_resistance_1s']
    return baseline*resistance_ratio(design(c,model['degree'],damage),model['parameters'])


def scores(model,cases,masks=None):
    rows={};source='resistance' if model['kind']=='10ms' else 'resistance_1s'
    for c in cases:
        m=np.ones(len(c['pulse_days']),dtype=bool) if masks is None else masks[c['id']]
        if not m.any():continue
        error=(predict(model,c)/c[source]-1)[m]
        rows[c['id']]=dict(split=c['split'],rmse_fraction=float(np.sqrt(np.mean(error**2))),
                          rmse_mohm=float(1000*np.sqrt(np.mean((predict(model,c)[m]-c[source][m])**2))))
    return dict(cases=rows,aggregate={s:float(np.sqrt(np.mean([r['rmse_fraction']**2 for r in rows.values() if r['split']==s])))
                                    for s in {r['split'] for r in rows.values()}})


def run(series,seed_path,capacity_path,output,monitor=None):
    begin(output,__file__,series,monitor);_,cases=load_cases(series)
    warm=[c for c in cases if c['configuration']['age_type'] in ('1','2') and float(c['configuration']['age_temp'])>=25]
    train=[c for c in warm if c['split']=='fit']
    seed=json.loads(seed_path.read_text());capacity=json.loads(capacity_path.read_text())
    st=state(output,'1/4 Resistance growth','R/R0=exp(a*D+b*D^2+E*(1/Tpulse-1/Tinitial)); D from previous measured capacity')
    publish(output,st,monitor);models={};reports={};selection={}
    masks={c['id']:np.arange(len(c['pulse_days']))%3!=2 for c in train}
    checks={c['id']:~masks[c['id']] for c in train}
    for kind in ('10ms','1s'):
        choices=[]
        for degree in (1,2):
            model=fit(train,degree,kind,seed,masks);score=scores(model,train,checks)['aggregate']['fit']
            choices.append((score,degree))
        degree=min(choices)[1];models[kind]=fit(train,degree,kind,seed)
        selection[kind]=choices;reports[kind]=dict(warm=scores(models[kind],warm),all=scores(models[kind],cases))
    frozen=dict(status='conditional candidate, not native promotion',models=models,source_seed=str(seed_path),
        capacity_observation='Previous measured RT checkup; descriptive R(capacity), not a forward degradation forecast',
        protocol='RT, after charge, 50% SOC; temperature correction relative to initial pulse',
        equations='R=R0*exp(sum_k a_k*D^k+b*1000*(1/Tpulse-1/Tinitial)); D=max(0,1-Cprevious/C0)',
        limits='1s includes polarization; never add it to 10ms as a second Joule source')
    curves=[];coupled={}
    for c in cases:
        r=predict(models['10ms'],c)
        row=dict(id=c['id'],split=c['split'],configuration=c['configuration'],days=c['days'].tolist(),nominal_charges=c['nominal_charges'].tolist(),
            measured=c['capacity'].tolist(),predicted=[],error_ah=[],capacity_rmse_ah=0.,pulse_days=c['pulse_days'].tolist(),
            measured_mohm=(c['resistance']*1000).tolist(),predicted_mohm=(r*1000).tolist(),measured_1s_mohm=(c['resistance_1s']*1000).tolist(),
            resistance_rmse_mohm=float(1000*np.sqrt(np.mean((r-c['resistance'])**2))))
        if c['configuration']['age_type']=='2' and float(c['configuration']['age_temp'])>=25:
            d=1-capacity_predict(capacity,c,q=c['pulse_nominal_charges'])
            cr=predict(models['10ms'],c,d);coupled[c['id']]=dict(split=c['split'],rmse_fraction=float(np.sqrt(np.mean((cr/c['resistance']-1)**2))))
        curves.append(row)
    report=dict(selection=selection,scores=reports,coupled_warm_capacity_model=coupled,calibration_complete=False)
    atomic_json(output/'frozen-candidate.json',frozen);atomic_json(output/'report.json',report)
    st.update(status='stage complete',cases=curves,parameters=frozen,evaluations=4,
        assessment=f"Warm-cell 10ms RMSE: {reports['10ms']['warm']['aggregate']}; capacity plot is measured input, not predicted")
    publish(output,st,monitor)
    print(json.dumps({kind:reports[kind]['warm']['aggregate'] for kind in models}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('series','seed','capacity','output'):p.add_argument(name,type=Path)
    p.add_argument('--monitor',type=Path);a=p.parse_args();run(a.series,a.seed,a.capacity,a.output,a.monitor)
