"""Analytic HG2 log/power response with Gaussian analytic coefficient surfaces.

No throughput knots. Uses the same fixed-fixture scope as empirical_aging.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist

from .calibrate import atomic_json
from .aging_evaluation import scores as evaluate_scores, curves as evaluate_curves
from .model import load_cases
from .thermal_series import digest
from .empirical_aging import stress,weights
from .analytic_aging import response,features,unpack


def predict(model,c,q=None):
    q=c['nominal_charges'] if q is None else np.asarray(q)
    if np.any(q<0) or np.any(~np.isfinite(q)):raise ValueError('Invalid throughput')
    f=weights(stress(c['configuration']),np.asarray(model['centers']),model['width'])
    return response(np.asarray(model['parameters']),f,q,'log_power')


def fit(cases,seed,width,penalty,masks=None):
    centers=np.unique([stress(c['configuration']) for c in cases],axis=0);n=len(centers)
    f=[];q=[];y=[];sample_weight=[]
    for c in cases:
        m=c['days']>0 if masks is None else masks[c['id']]
        if not m.any():continue
        f.append(np.tile(weights(stress(c['configuration']),centers,width),(m.sum(),1)))
        q.append(c['nominal_charges'][m]);y.append(c['capacity'][m]/c['initial_capacity'])
        sample_weight.append(np.full(m.sum(),1/np.sqrt(m.sum())))
    f=np.concatenate(f);q=np.concatenate(q);y=np.concatenate(y);sample_weight=np.concatenate(sample_weight)
    if 'centers' in seed:
        initial=np.asarray(seed['parameters']).copy()
    else:
        p=np.asarray(seed['parameters']);old_n=len(seed['feature_names']);values=[]
        for center in centers:
            c=next(c for c in cases if np.array_equal(stress(c['configuration']),center))
            fs=features(c['configuration'],seed['interactions'])
            values.append([fs@p[:old_n],fs@p[old_n:2*old_n],fs[:len(p)-2*old_n-1]@p[2*old_n:-1]])
        initial=np.r_[np.asarray(values).T.ravel(),p[-1]]
    # Local slope regularization, not a penalty on dimensional intercepts.
    distance=cdist(centers,centers)
    i,j=np.where(np.triu((distance>0)&(distance<=1.5),1))
    def residual(p):
        values=p[:-1].reshape(3,n)
        regular=(values[:,i]-values[:,j])/np.maximum(distance[i,j],.2)
        return np.r_[(response(p,f,q,'log_power')-y)*sample_weight,penalty*regular.ravel()]
    lo=np.full(len(initial),-12.);hi=np.full(len(initial),12.);lo[-1]=np.log(5);hi[-1]=np.log(1500)
    result=least_squares(residual,initial,bounds=(lo,hi),jac='cs',max_nfev=600,
                         ftol=1e-9,gtol=1e-9,xtol=1e-9)
    return dict(family='log_power_gaussian_coefficients',centers=centers.tolist(),width=width,penalty=penalty,
                parameters=result.x.tolist(),optimizer_success=bool(result.success),evaluations=result.nfev,
                training_cells=[c['id'] for c in cases])


def scores(model,cases,masks=None):
    return evaluate_scores(predict,model,cases,masks)


def curves(model,cases):
    return evaluate_curves(predict,model,cases)


def run(series,seed_path,output):
    output.mkdir(parents=True,exist_ok=False)
    for module in (Path(__file__),Path(__file__).with_name('analytic_aging.py'),Path(__file__).with_name('empirical_aging.py')):
        (output/module.name).write_text(module.read_text())
    _,catalog=load_cases(series);cases=[c for c in catalog if c['configuration']['age_type']=='2']
    training=[c for c in cases if c['split']=='fit'];seed=json.loads(seed_path.read_text())
    state=dict(status='running',stage='Analytic log/power response and Gaussian coefficient surfaces',run=output.name,cases=[],
               model='C/C0=exp(-A*log(1+Q/tau)-(Q/K)^p); analytic coefficient dependence on cycling stress',
               holdout='Other cells/conditions excluded from selection and fitting',evaluations=0)
    atomic_json(output/'status.json',state)
    masks={c['id']:(np.arange(len(c['days']))%3!=2)&(c['days']>0) for c in training}
    checks={c['id']:np.arange(len(c['days']))%3==2 for c in training}
    history=[];best=None
    for width in (.15,.35,.7):
        for penalty in (.001,.005,.02):
            model=fit(training,seed,width,penalty,masks)
            score=scores(model,training,checks)['aggregate']['fit']
            history.append(dict(width=width,penalty=penalty,missing_point_rmse_fraction=score,converged=model['optimizer_success']))
            atomic_json(output/f'candidate-{len(history):02d}.json',model)
            print(json.dumps(history[-1]),flush=True)
            if best is None or score<best[0]:
                best=(score,model);state.update(cases=curves(model,training),evaluations=len(history),assessment=str(history[-1]))
                atomic_json(output/'status.json',state)
    choice=best[1];model=fit(training,choice,choice['width'],choice['penalty'])
    report=scores(model,cases)
    prefix={c['id']:(c['days']>0)&(c['days']<=.7*c['days'][-1]) for c in training}
    tail={c['id']:c['days']>.7*c['days'][-1] for c in training}
    early=fit(training,model,model['width'],model['penalty'],prefix)
    report.update(selection=history,temporal_diagnostic=scores(early,training,tail),calibration_complete=False,
        temporal_limit='Full-history seed/selection reused; diagnostic only, not prospective validation',
        scope='Empirical response of HG2 KIT fixed cycling fixtures. Nominal bath T, not local core T; no native promotion')
    model.update(status='analytic empirical candidate, not promoted',scope=report['scope'],source_seed=str(seed_path),
        equation='C/C0=exp(-A*log(1+Q/tau)-(Q/K)^p); Q=positive_Ah/3Ah',
        coefficient_equations=['w_j=exp(-||s-s_j||^2/(2*width^2))/sum_i exp(-||s-s_i||^2/(2*width^2))',
            'A=.0009*tau*sigmoid(sum_j w_j*a_j)','K=100+exp(sum_j w_j*b_j)',
            'p=2+8*sigmoid(sum_j w_j*g_j)','tau=exp(z)'],
        parameter_layout='a:n_centers, b:n_centers, g:n_centers, z:1',
        stress_definition=seed['stress_definition'],fresh_cycle_loss_upper_bound=float(-np.expm1(-.001)))
    atomic_json(output/'frozen-candidate.json',model);atomic_json(output/'prefix-candidate.json',early)
    atomic_json(output/'report.json',report)
    state.update(status='analytic candidate evaluated',stage='Analytic formula frozen; development checks',cases=curves(model,cases),
                 parameters=model,assessment=str(report['aggregate']),evaluations=len(history))
    atomic_json(output/'status.json',state)
    atomic_json(output/'provenance.json',dict(sha256={str(p):digest(p) for p in (series,seed_path,*output.glob('*.py'))}))
    print(json.dumps(dict(aggregate=report['aggregate'],temporal_diagnostic=report['temporal_diagnostic']['aggregate'],
                         width=model['width'],penalty=model['penalty']),indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('series','seed','output'):p.add_argument(name,type=Path)
    a=p.parse_args();run(a.series,a.seed,a.output)
