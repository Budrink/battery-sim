"""Compact analytic HG2 capacity response, scoped to fixed cycling fixtures.

Fits measured throughput and programmed stresses. No inferred microscopic R1
meaning; native heat, chemistry and fixture parameters remain unchanged.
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

from .calibrate import atomic_json
from .aging_evaluation import scores as evaluate_scores, curves as evaluate_curves
from .empirical_aging import stress, predict as spline_predict
from .model import load_cases
from .thermal_series import digest

FEATURE_NAMES=['1','T','c','d','l','u','T*c','T*l','T*u','c*l','c*u','l*u']
EXTENDED_NAMES=FEATURE_NAMES+['T*d','d*l','d*u','c*c']


def features(configuration,interactions=True):
    t,c,d,l,u=stress(configuration)
    f=np.array([1.,t,c,d,l,u,t*c,t*l,t*u,c*l,c*u,l*u])
    if interactions=='extended':return np.r_[f,t*d,d*l,d*u,c*c]
    return f if interactions else f[:6]


def sigmoid(x):return 1/(1+np.exp(-x))


def unpack(p,f):
    n=f.shape[-1]
    epsilon=.0009*sigmoid(f@p[:n])
    knee=100.+np.exp(f@p[n:2*n])
    power_dim=len(p)-2*n-1
    power=2.+8.*sigmoid(f[...,:power_dim]@p[2*n:-1])
    tau=np.exp(p[-1])
    return epsilon,knee,power,tau


def response(p,f,q,family):
    epsilon,knee,power,tau=unpack(p,f)
    return np.exp(-cycle_hazard(q,epsilon,tau,knee,power,family))


def predict(model,c,q=None):
    q=c['nominal_charges'] if q is None else np.asarray(q)
    if np.any(q<0) or np.any(~np.isfinite(q)):raise ValueError('Invalid throughput')
    f=features(c['configuration'],model['interactions'])
    return response(np.asarray(model['parameters']),f,q,model['family'])


def fit(cases,family,interactions,penalty,initial=None,masks=None,targets=None,callback=None):
    fs=[];qs=[];ys=[];ws=[]
    for c in cases:
        m=c['days']>0 if masks is None else masks[c['id']]
        if not m.any():continue
        f=features(c['configuration'],interactions)
        fs.append(np.tile(f,(m.sum(),1)));qs.append(c['nominal_charges'][m])
        ys.append((c['capacity']/c['initial_capacity'] if targets is None else targets[c['id']])[m])
        ws.append(np.full(m.sum(),1/np.sqrt(m.sum())))
    f=np.concatenate(fs);q=np.concatenate(qs);y=np.concatenate(ys);w=np.concatenate(ws);n=f.shape[1]
    power_dim=6 if interactions=='extended' else 3
    if initial is None:
        initial=np.zeros(2*n+power_dim+1);initial[0]=0.;initial[n]=np.log(1400.);initial[2*n]=-1.;initial[-1]=np.log(150.)
    # Only stress slopes regularized; intercepts and shared tau have physical units.
    indices=np.r_[np.arange(1,n),np.arange(n+1,2*n),np.arange(2*n+1,2*n+power_dim)]
    calls=[0];best=[np.inf]
    def residual(p):
        r=(response(p,f,q,family)-y)*w
        if not np.iscomplexobj(p) and callback is not None:
            value=float(r@r)
            if value<best[0] and calls[0]%10==0:callback(p,value)
            best[0]=min(value,best[0]);calls[0]+=1
        return np.r_[r,penalty*p[indices]]
    lo=np.full(len(initial),-12.);hi=np.full(len(initial),12.)
    lo[-1]=np.log(5.);hi[-1]=np.log(1500.)
    result=least_squares(residual,initial,bounds=(lo,hi),jac='cs',max_nfev=500,
                         ftol=1e-9,xtol=1e-9,gtol=1e-9)
    return dict(family=family,interactions=interactions,penalty=penalty,parameters=result.x.tolist(),
        feature_names=EXTENDED_NAMES if interactions=='extended' else FEATURE_NAMES if interactions else FEATURE_NAMES[:6],
        optimizer_success=bool(result.success),optimizer_message=result.message,evaluations=result.nfev,
        training_cells=[c['id'] for c in cases])


def scores(model,cases,masks=None):
    return evaluate_scores(predict,model,cases,masks)


def curves(model,cases):
    return evaluate_curves(predict,model,cases)


def run(series,seed,output,analytic_seed=None):
    output.mkdir(parents=True,exist_ok=False)
    (output/'source.py').write_text(Path(__file__).read_text())
    _,catalog=load_cases(series);cases=[c for c in catalog if c['configuration']['age_type']=='2']
    training=[c for c in cases if c['split']=='fit']
    prior=json.loads(seed.read_text())
    target={c['id']:spline_predict(prior,c) for c in training}
    state=dict(status='running',stage='Analytic approximation; spline-derived initialization',run=output.name,cases=[],evaluations=0,
        model='C/C0=exp(-epsilon*tau*f(Q/tau)-(Q/K)^p); common stress-dependent coefficients',
        holdout='Other cells and conditions excluded from fitting and family selection')
    atomic_json(output/'status.json',state)
    masks={c['id']:(np.arange(len(c['days']))%3!=2)&(c['days']>0) for c in training}
    checks={c['id']:(np.arange(len(c['days']))%3==2) for c in training}
    history=[];selected=None
    for family in ('log_power','saturation_power'):
        for interactions in (('extended',) if analytic_seed else (False,True)):
            # Compress the learned spline into the new formula before fitting observations.
            initial=None
            if analytic_seed:
                previous=json.loads(analytic_seed.read_text());old=np.asarray(previous['parameters'])
                old_n=len(previous['feature_names']);new_n=len(EXTENDED_NAMES)
                initial=np.zeros(2*new_n+7)
                initial[:old_n]=old[:old_n];initial[new_n:new_n+old_n]=old[old_n:2*old_n]
                initial[2*new_n:2*new_n+len(old)-2*old_n-1]=old[2*old_n:-1];initial[-1]=old[-1]
            distilled=fit(training,family,interactions,.003,initial,targets=target)
            atomic_json(output/f'seed-{family}-{interactions}.json',distilled)
            for penalty in (.001,.005,.02):
                def update(p,value):
                    model=dict(distilled,parameters=p.tolist())
                    state.update(cases=curves(model,training),stage=f'{family}, interactions={interactions}, penalty={penalty}',
                                 assessment=f'Training RMSE {np.sqrt(value/len(training)):.4f}')
                    atomic_json(output/'status.json',state)
                model=fit(training,family,interactions,penalty,distilled['parameters'],masks,callback=update)
                score=scores(model,training,checks)['aggregate']['fit']
                row=dict(family=family,interactions=interactions,penalty=penalty,missing_point_rmse_fraction=score,
                         converged=model['optimizer_success'])
                history.append(row);print(json.dumps(row),flush=True)
                atomic_json(output/f'candidate-{len(history):02d}.json',model)
                if selected is None or score<selected[0]:selected=(score,model)
    choice=selected[1]
    model=fit(training,choice['family'],choice['interactions'],choice['penalty'],choice['parameters'])
    report=scores(model,cases)
    # Diagnostic forward extrapolation, with explicit inherited selection/seed limits.
    prefix={c['id']:(c['days']>0)&(c['days']<=.7*c['days'][-1]) for c in training}
    tail={c['id']:c['days']>.7*c['days'][-1] for c in training}
    early=fit(training,choice['family'],choice['interactions'],choice['penalty'],model['parameters'],prefix)
    report.update(selection=history,temporal_diagnostic=scores(early,training,tail),calibration_complete=False,
        temporal_limit='Family/smoothness/initialization use complete fit histories; prefix refit is a diagnostic, not independent prospective validation',
        scope='Empirical fixed HG2 KIT cycling fixtures; programmed bath temperature, not core-temperature kinetics; no native promotion')
    model.update(status='analytic empirical candidate; not promoted',source_seed=str(seed),scope=report['scope'],
        stress_definition=['T=(Tbath_C-25)/15','c=log(Icharge_A)/log(3)','d=log(abs(Idischarge_A))/log(3)',
                           'l=(Vmin-2.5)/.749','u=(Vmax-4.092)/.108'],
        equation='C/C0=exp[-epsilon*tau*f(Q/tau)-(Q/K)^p]; Q=positive_Ah/3Ah',
        f='log(1+x)' if model['family']=='log_power' else '1-exp(-x)',
        coefficient_equations=['epsilon=.0009*sigmoid(F*a)','K=100+exp(F*b)',
                               'p=2+8*sigmoid(F[:len(g)]*g)','tau=exp(z)'],
        parameter_layout='a:len(F), b:len(F), g:remaining except final z, z:1',fresh_cycle_loss_upper_bound=float(-np.expm1(-.001)))
    atomic_json(output/'frozen-candidate.json',model);atomic_json(output/'prefix-candidate.json',early)
    atomic_json(output/'report.json',report)
    state.update(status='analytic candidate evaluated',stage='Analytic formula frozen; all development checks displayed',
                 cases=curves(model,cases),parameters=model,assessment=str(report['aggregate']),evaluations=len(history))
    atomic_json(output/'status.json',state)
    atomic_json(output/'provenance.json',dict(sha256={str(p):digest(p) for p in (series,seed,output/'source.py')},
        analytic_seed=str(analytic_seed) if analytic_seed else None,
        thermal_prior='examples/calibration/hg2-kit-cycle-heat-candidate-20261119-r3.json; unchanged'))
    print(json.dumps(dict(choice={k:model[k] for k in ('family','interactions','penalty','evaluations','optimizer_success')},
        aggregate=report['aggregate'],temporal_diagnostic=report['temporal_diagnostic']['aggregate']),indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('series','seed','output'):p.add_argument(name,type=Path)
    p.add_argument('--analytic-seed',type=Path)
    a=p.parse_args();run(a.series,a.seed,a.output,a.analytic_seed)
