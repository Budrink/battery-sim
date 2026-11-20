"""Fixed-protocol total aging against calendar age and charge throughput.

The two exposures are correlated. This is a conditional total-loss law, not
an identified split into calendar and cycling damage; never add them again.
Select the exposure mixture using withheld training-cell references only.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .sources import digest, save


def dose(case, weight):
    q=np.array([r['positive_nominal_charges'] for r in case['references']])/1000
    t=np.array([r['days'] for r in case['references']])/365
    if np.any(np.diff(q)<0) or np.any(np.diff(t)<0) or q[0]!=0 or t[0]!=0:
        raise ValueError('Invalid initial-referenced positive exposures')
    return weight*q+(1-weight)*t


def response(parameters, case):
    x=dose(case,parameters['positive_charge_weight'])
    return np.exp(-parameters['a']*x**parameters['power'])


def run(prior_path, development_series, output):
    prior=json.loads(prior_path.read_text())
    if prior['model_id']!='panasonic-ncr18650b':raise ValueError('Wrong model')
    output.mkdir(parents=True,exist_ok=False)
    (output/'source.py').write_bytes(Path(__file__).read_bytes())
    fit_series=Path(prior['source_series'])
    manifest=json.loads((fit_series/'manifest.json').read_text())
    cases=[]
    for r in manifest['cases']:
        if r['split']!='fit':raise ValueError('Only training cells select exposure law')
        p=fit_series/(r['id']+'.json')
        if digest(p)!=r['derived_sha256']:raise ValueError('Prepared source changed')
        cases.append(json.loads(p.read_text()))
    def fit(weight, full, start):
        def residual(p):
            parts=[]
            for c in cases:
                y=np.array([r['capacity_ah'] for r in c['references']]); n=np.arange(len(y))
                mask=(n>0) & (np.ones(len(n),bool) if full else n%3!=2)
                v=response(dict(a=np.exp(p[0]),power=p[1],positive_charge_weight=weight),c)
                parts.append((v[mask]-y[mask]/y[0])/np.sqrt(mask.sum()))
            return np.concatenate(parts)
        r=least_squares(residual,start,bounds=([-15.,.1],[5.,6.]),jac='cs',max_nfev=1000)
        if not r.success:raise ValueError('Exposure fit did not converge')
        return r.x
    history=[];best=None
    for weight in (1.,.75,.5,.25,0.):
        # Retain the prior terminal prediction for numerical initialization.
        c=cases[0]; q=dose(c,1.)[-1]; x=dose(c,weight)[-1]
        start=np.array([np.log(prior['a'])+prior['power']*np.log(q/x),prior['power']])
        p=fit(weight,False,start);score=[]
        for c in cases:
            y=np.array([r['capacity_ah'] for r in c['references']]);mask=np.arange(len(y))%3==2
            prediction=response(dict(a=np.exp(p[0]),power=p[1],positive_charge_weight=weight),c)
            score.append(np.mean((prediction[mask]-y[mask]/y[0])**2))
        score=float(np.sqrt(np.mean(score)))
        history.append(dict(positive_charge_weight=weight,withheld_training_rmse_fraction=score))
        if best is None or score<best[0]:best=(score,weight,p)
    score,weight,start=best;p=fit(weight,True,start)
    profile=dict(prior,a=float(np.exp(p[0])),power=float(p[1]),positive_charge_weight=weight,
        equation='C/C0=exp[-a*(w*Npositive/1000+(1-w)*days/365)^power]',
        retained_prior=str(prior_path),retained_prior_sha256=digest(prior_path),family='conditional_total_exposure',
        selection=history,qualification='candidate',native_installed=False,
        limits=prior['limits']+['Calendar and charge mixtures are correlated; not uniquely identified mechanisms',
                              'Total fixed-protocol loss; do not add an independent calendar/cycling loss'])
    save(output/'frozen-candidate.json',profile)
    frozen=digest(output/'frozen-candidate.json')
    # Read other-cell references only after the coefficients have been frozen.
    manifest=json.loads((development_series/'manifest.json').read_text())
    for r in manifest['cases']:
        if r['split']!='development_check':raise ValueError('Final or training cell in development input')
        path=development_series/(r['id']+'.json')
        if digest(path)!=r['derived_sha256']:raise ValueError('Prepared development changed')
        c=json.loads(path.read_text())
        if c['protocol']!=prior['protocol'] or c['condition']!=prior['condition']:raise ValueError('Different protocol')
        cases.append(c)
    reports={};curves=[]
    for c in cases:
        y=np.array([r['capacity_ah'] for r in c['references']]);pred=y[0]*response(profile,c);error=(pred-y)/y[0]
        old=y[0]*response(dict(prior,positive_charge_weight=1.),c)
        reports[c['id']]=dict(split=c['split'],rmse_fraction=float(np.sqrt(np.mean(error**2))),
            max_abs_fraction=float(abs(error).max()),baseline_rmse_fraction=float(np.sqrt(np.mean(((old-y)/y[0])**2))))
        curves.append(dict(id=c['id']+' / '+prior['protocol'],split=c['split'],
            days=[r['days'] for r in c['references']],measured_capacity_ah=y.tolist(),predicted_capacity_ah=pred.tolist(),rmse_fraction=reports[c['id']]['rmse_fraction']))
    save(output/'report.json',dict(cases=reports,selection=history,parameters_unchanged=digest(output/'frozen-candidate.json')==frozen,final_validation_opened=False))
    save(output/'status.json',dict(kind='calendar_capacity',model=prior['model_id'],run=output.name,cases=curves,
        status='conditional exposure candidate complete',stage=prior['protocol']+' training-only exposure selection',
        holdout='Final physical cells excluded',assessment='Total protocol aging; correlated calendar/charge exposure, no unique mechanism decomposition'))
    print(prior['protocol'],weight,json.dumps(reports),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('prior','development_series','output'):p.add_argument(key,type=Path)
    a=p.parse_args();run(a.prior,a.development_series,a.output)
