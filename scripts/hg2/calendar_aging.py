"""Calendar HG2 response with explicit small charge exposure from checkups."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
if __package__ == 'hg2':
    from battery_models.aging import calendar_hazard
else:
    from ..battery_models.aging import calendar_hazard
from .model import load_cases
from .calibrate import atomic_json
from .stage_io import begin,publish,state
from .aging_evaluation import scores as evaluate_scores,curves as evaluate_curves


def features(cfg):
    t=(float(cfg['age_temp'])-25)/15;s=(float(cfg['age_soc'])-50)/40
    return np.array([1.,t,s,t*s,s*s,t*s*s])


def response(p,f,t,q,family,epsilon):
    rate=np.exp(f@p[:6]);tau=np.exp(p[6])
    return np.exp(-calendar_hazard(t,q,rate,tau,p[7],epsilon,family))


def predict(model,c):
    return response(np.asarray(model['parameters']),features(c['configuration']),c['days'],c['nominal_charges'],
                    model['family'],model['epsilon'])


def fit(cases,seed,family,penalty,masks=None,initial=None):
    if initial is None:
        old=seed['calendar_hazard_per_day'];f=[];v=[]
        for key,value in old.items():
            temp,soc=key.split('_');f.append(features(dict(age_temp=temp[:-1],age_soc=soc[:-3])));v.append(np.log(value))
        initial=np.r_[np.linalg.lstsq(np.array(f),v,rcond=None)[0],np.log(100.),.5]
    f=[];t=[];q=[];y=[];w=[]
    for c in cases:
        mask=c['days']>0 if masks is None else masks[c['id']]
        if not mask.any():continue
        f.append(np.tile(features(c['configuration']),(mask.sum(),1)));t.append(c['days'][mask]);q.append(c['nominal_charges'][mask])
        y.append(c['capacity'][mask]/c['initial_capacity']);w.append(np.full(mask.sum(),1/np.sqrt(mask.sum())))
    f=np.concatenate(f);t=np.concatenate(t);q=np.concatenate(q);y=np.concatenate(y);w=np.concatenate(w)
    epsilon=seed['charge_degradation_per_nominal_charge']
    def residual(p):return np.r_[(response(p,f,t,q,family,epsilon)-y)*w,penalty*p[1:6]]
    result=least_squares(residual,initial,bounds=(np.r_[-20.,np.full(5,-8.),np.log(1.),.1],np.r_[-2.,np.full(5,8.),np.log(5000.),1.5]),
                         jac='cs',max_nfev=500,ftol=1e-10,xtol=1e-10,gtol=1e-10)
    return dict(family=family,penalty=penalty,parameters=result.x.tolist(),epsilon=epsilon,optimizer_success=bool(result.success))


def run(series,seed_path,output,monitor=None):
    begin(output,__file__,series,monitor);_,catalog=load_cases(series)
    cases=[c for c in catalog if c['configuration']['age_type']=='1'];training=[c for c in cases if c['split']=='fit']
    seed=json.loads(seed_path.read_text());st=state(output,'2/4 Calendar aging','Calendar time + separately retained charge damage from checkups; 0/10/25/40 C, 10/50/90/100% SOC')
    publish(output,st,monitor)
    masks={c['id']:(np.arange(len(c['days']))%3!=2)&(c['days']>0) for c in training}
    checks={c['id']:np.arange(len(c['days']))%3==2 for c in training}
    history=[];best=None
    for family in ('linear','log','power'):
        for penalty in (.001,.01):
            model=fit(training,seed,family,penalty,masks)
            score=evaluate_scores(predict,model,training,checks)['aggregate']['fit']
            history.append(dict(family=family,penalty=penalty,missing_point_rmse_fraction=score))
            atomic_json(output/f'candidate-{len(history)}.json',model)
            if best is None or score<best[0]:
                best=(score,model);st.update(cases=evaluate_curves(predict,model,training),evaluations=len(history),assessment=str(history[-1]))
                publish(output,st,monitor)
    choice=best[1];model=fit(training,seed,choice['family'],choice['penalty'],initial=choice['parameters'])
    report=evaluate_scores(predict,model,cases);report.update(selection=history,calibration_complete=False,
        identifiability='Charge epsilon fixed from earlier warm candidate; calendar/cycling split remains conditional on it')
    model.update(status='calendar candidate, not native promotion',source_seed=str(seed_path),
        equations='C/C0=exp(-a(T,SOC)*clock(t)-epsilon*Q); a=exp(F*coeff), t in days; Q=positive_Ah/3Ah',
        feature_names=['1','(T-25)/15','(SOC-50)/40','T*S','S^2','T*S^2'],
        clock='t' if model['family']=='linear' else 'tau*log(1+t/tau)' if model['family']=='log' else 'tau*((1+t/tau)^beta-1)/beta',
        parameter_layout='6 rate coefficients, log(tau_days), beta',
        scope='KIT nominal storage conditions; checkup charge nonzero; not high-temperature R1 or native coupling')
    atomic_json(output/'frozen-candidate.json',model);atomic_json(output/'report.json',report)
    st.update(status='stage complete',cases=evaluate_curves(predict,model,cases),parameters=model,assessment=str(report['aggregate']),evaluations=len(history))
    publish(output,st,monitor);print(json.dumps(dict(choice=model['family'],scores=report['aggregate'],parameters=model['parameters'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('series','seed','output'):p.add_argument(name,type=Path)
    p.add_argument('--monitor',type=Path);a=p.parse_args();run(a.series,a.seed,a.output,a.monitor)
