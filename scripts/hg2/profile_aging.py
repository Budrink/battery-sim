"""WLTP transfer using measured throughput and coarse current-history descriptors.

30 s current-weighted moments are aging proxies, NOT resolved I^2R energy.
The SOC-window to OCV mapping is explicit, not a measured terminal cutoff.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
if __package__ == 'hg2':
    from battery_models.aging import cycle_hazard
else:
    from ..battery_models.aging import cycle_hazard
from .model import load_cases
from .analytic_aging import features,response
from .thermal_series import EPOCH,digest
from .calibrate import atomic_json
from .stage_io import begin,publish,state
from .aging_evaluation import scores as evaluate_scores,curves as evaluate_curves


def intervals(c,folder):
    path=folder/('cell_log_age_30s_'+c['id']+'.csv')
    a=np.loadtxt(path,delimiter=';',skiprows=1,usecols=(0,3,4))
    a=a[a[:,0]+EPOCH<=c['time'][-1]+30]
    if not np.isfinite(a).all() or np.any(np.diff(a[:,0])<=0):raise ValueError('Invalid raw profile history '+c['id'])
    t=a[:,0]+EPOCH;i=a[:,1];dt=np.diff(t);index=np.searchsorted(t,c['time'],side='right')-1
    if index[0]<0 or t[-1]<c['time'][-1]-30:raise ValueError('Profile observations outside history')
    plus=np.maximum(i[:-1],0.);minus=np.maximum(-i[:-1],0.)
    # Left-held integral never uses a future current observation.
    sums=np.c_[plus*dt,minus*dt,plus**2*dt,minus**2*dt]
    total=np.vstack([np.zeros(4),np.cumsum(sums,axis=0)])[index]
    part=np.diff(total,axis=0)
    if np.any(part[:,:2]<=0):raise ValueError('Missing charging/discharging interval')
    observed=np.diff(c['nominal_charges']);raw=part[:,0]/10800.
    return dict(charge_a=(part[:,2]/part[:,0]).tolist(),discharge_a=(part[:,3]/part[:,1]).tolist(),
                measured_nominal_charges=observed.tolist(),raw_positive_nominal_charges=raw.tolist(),
                charge_relative_error=float(np.max(abs(raw/observed-1.))),
                max_gap_s=float(dt.max()),source_sha256=digest(path),source=str(path),
                current_proxy_outside_constant_cycle_domain=int(np.sum((part[:,2]/part[:,0]<1.)|(part[:,2]/part[:,0]>5.)|
                                                                      (part[:,3]/part[:,1]<1.)|(part[:,3]/part[:,1]>3.))),
                limitation='30s averaged current squared misses sub-bin variation; not a Joule-energy reconstruction')


def base_hazard(c,exposure,base,return_terms=False):
    profile=int(c['configuration']['age_profile'])
    if profile not in (2,3,4):raise ValueError('Unknown WLTP profile')
    increments=[];terms=[];p=np.array(base['parameters'])
    # Documented 10..100 / 10..90 SOC windows mapped to nominal OCVs from KIT cfg.
    upper=4.2 if profile==2 else 4.089
    for k,(charge,discharge) in enumerate(zip(exposure['charge_a'],exposure['discharge_a'])):
        cfg=dict(c['configuration'],I_chg_max_cyc_A=str(charge),I_dischg_max_cyc_A=str(-discharge),V_min_cyc_V='3.3',V_max_cyc_V=str(upper))
        f=features(cfg,base['interactions']);n=f.shape[-1]
        # Calculate hazard directly, avoiding loss of information when exp(-H) underflows.
        from .analytic_aging import unpack
        epsilon,knee,power,tau=unpack(p,f)
        q=c['nominal_charges'][k:k+2]
        h=cycle_hazard(q,epsilon,tau,knee,power)
        increments.append(float(h[1]-h[0]))
        terms.append([epsilon,tau,knee,power,q[0],q[1]])
    hazard=np.r_[0.,np.cumsum(increments)]
    return (hazard,np.asarray(terms)) if return_terms else hazard


def factors(c,degree):
    t=(float(c['configuration']['age_temp'])-25)/25
    return np.array([1.,t])[:degree]


def predict(model,c):
    alpha=np.exp(factors(c,model['degree'])@np.array(model['parameters']))
    if model.get('family','amplitude')=='amplitude':hazard=alpha*c['base_hazard']
    else:
        epsilon,tau,knee,power,lo,hi=c['hazard_terms'].T
        def h(q):return cycle_hazard(alpha*q,epsilon,tau,knee,power)
        hazard=np.r_[0.,np.cumsum(h(hi)-h(lo))]
    return np.exp(-hazard)


def fit(cases,degree,masks=None,initial=None,family='amplitude'):
    if initial is None:initial=np.zeros(degree) # alpha=1 preserves the retained cycling model exactly.
    def residual(p):
        values=[]
        model=dict(degree=degree,parameters=p,family=family)
        for c in cases:
            m=c['days']>0 if masks is None else masks[c['id']]
            if m.any():values.extend((predict(model,c)[m]-c['capacity'][m]/c['initial_capacity'])/np.sqrt(m.sum()))
        return np.r_[values,.01*p[1:]]
    r=least_squares(residual,initial,bounds=(-8.,8.),jac='cs',max_nfev=300)
    return dict(degree=degree,parameters=r.x.tolist(),family=family,optimizer_success=bool(r.success))


def run(series,folder,warm_path,cold_path,output,monitor=None,exposure_path=None,seed_path=None):
    begin(output,__file__,series,monitor);_,catalog=load_cases(series)
    cases=[c for c in catalog if c['configuration']['age_type']=='3']
    warm=json.loads(warm_path.read_text());cold=json.loads(cold_path.read_text())
    st=state(output,'4/4 WLTP profile aging','Measured N and 30s current-weighted proxies; retained warm/cold response; no gas/thermal refit')
    publish(output,st,monitor);exposures={}
    cached=json.loads(exposure_path.read_text()) if exposure_path else None
    for c in cases:
        e=cached[c['id']] if cached else intervals(c,folder);exposures[c['id']]=e
        if not np.allclose(e['measured_nominal_charges'],np.diff(c['nominal_charges']),rtol=0,atol=1e-12):raise ValueError('Exposure mismatch')
        c['base_hazard'],c['hazard_terms']=base_hazard(c,e,warm if float(c['configuration']['age_temp'])>=25 else cold,True)
        print(c['id'],'intervals',len(e['charge_a']),'charge discrepancy',e['charge_relative_error'],flush=True)
        st.update(assessment=f"Prepared current history {len(exposures)}/{len(cases)}: {c['id']}");publish(output,st,monitor)
    atomic_json(output/'exposures.json',exposures)
    baseline=dict(degree=1,parameters=[0.]);atomic_json(output/'baseline-report.json',evaluate_scores(predict,baseline,cases))
    train=[c for c in cases if c['split']=='fit']
    masks={c['id']:(np.arange(len(c['days']))%3!=2)&(c['days']>0) for c in train}
    checks={c['id']:np.arange(len(c['days']))%3==2 for c in train}
    choices=[]
    previous=json.loads(seed_path.read_text()) if seed_path else None
    for family in (('amplitude','clock') if previous else ('amplitude',)):
        for degree in (1,2):
            initial=np.zeros(degree)
            if previous:initial[:min(degree,len(previous['parameters']))]=previous['parameters'][:degree]
            if family=='clock':initial/=4.
            model=fit(train,degree,masks,initial,family);score=evaluate_scores(predict,model,train,checks)['aggregate']['fit']
            choices.append((score,model));atomic_json(output/f'candidate-{family}-{degree}.json',model)
    chosen=min(choices,key=lambda x:x[0])[1];model=fit(train,chosen['degree'],initial=chosen['parameters'],family=chosen['family'])
    report=evaluate_scores(predict,model,cases)
    report.update(selection=[dict(score=s,degree=m['degree'],family=m['family']) for s,m in choices],calibration_complete=False,
        holdout='Complete WLTP 10..90% profile withheld at all temperatures; extra-high and 10..100% profiles fit, third cells withheld',
        approximation='Coarse current moments and nominal OCV proxy for SOC window; conditional exposure screen, not resolved electrothermal validation',
        current_proxy_extrapolated_intervals=sum(e['current_proxy_outside_constant_cycle_domain'] for e in exposures.values()),
        maximum_charge_counter_discrepancy=max(e['charge_relative_error'] for e in exposures.values()))
    model.update(status='WLTP conditional candidate, not native promotion',warm_seed=str(warm_path),cold_seed=str(cold_path),
        equation='retention=exp(-alpha(T)*sum_i[H(N_i,s_i)-H(N_(i-1),s_i)]); alpha=exp(a0+a1*(T-25)/25)',
        window_proxy='SOC 10% -> 3.3 V nominal OCV; 90% -> 4.089 V; 100% -> 4.2 V; not terminal voltage observations',
        limits=report['approximation'],source_profiles='KIT Data Structure v05.3.xlsx cycling_profile_t: profiles 2,3,4')
    if model['family']=='clock':model['equation']='retention=exp(-sum_i[H(alpha*N_i,s_i)-H(alpha*N_(i-1),s_i)]); alpha=exp(a0+a1*(T-25)/25)'
    model.update(previous_candidate=str(seed_path) if seed_path else None,cached_exposures=str(exposure_path) if exposure_path else None)
    atomic_json(output/'frozen-candidate.json',model);atomic_json(output/'report.json',report)
    st.update(status='stage complete',cases=evaluate_curves(predict,model,cases),parameters=model,assessment=str(report['aggregate']),evaluations=2)
    publish(output,st,monitor);print(json.dumps(dict(scores=report['aggregate'],parameters=model['parameters'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('series','folder','warm','cold','output'):p.add_argument(name,type=Path)
    p.add_argument('--monitor',type=Path);p.add_argument('--exposures',type=Path);p.add_argument('--seed',type=Path)
    a=p.parse_args();run(a.series,a.folder,a.warm,a.cold,a.output,a.monitor,a.exposures,a.seed)
