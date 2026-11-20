"""Robust warm HG2 charge-deficit law, separate from capacity retention.

Identifies an electrical observation between equivalent empty RT checkups.
No microscopic chemistry, reaction enthalpy or native installation is implied.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scripts.hg2.empirical_aging import stress
from .sources import save,digest


def features(configuration):
    return np.r_[1.,stress(configuration)]


def response(parameters,configuration,charge_ah,family):
    p=np.asarray(parameters);f=features(configuration);q=np.asarray(charge_ah)
    if np.any(q<0) or not np.isfinite(q).all():raise ValueError('Finite nonnegative accepted charge required')
    if family=='linear':return np.exp(f@p)*q
    if family!='log_linear':raise ValueError('Unknown coulomb deficit family')
    a=np.exp(f@p[:6]);b=np.exp(f@p[6:12]);tau=np.exp(p[12])
    return a*tau*np.log1p(q/tau)+b*q


def fit(cases,family,penalty,masks,initial=None):
    if initial is None:
        rates=[max(c['final_coulomb_inefficiency_fraction'],1e-6) for c in cases]
        baseline=float(np.median(rates))
        first=np.r_[np.log(baseline),np.zeros(5)]
        initial=first if family=='linear' else np.r_[first,first-np.r_[np.log(2),np.zeros(5)],np.log(300.)]
    lower=np.tile(np.r_[-16.,np.full(5,-4.)],1 if family=='linear' else 2)
    upper=np.tile(np.r_[-2.,np.full(5,4.)],1 if family=='linear' else 2)
    if family!='linear':lower=np.r_[lower,np.log(10.)];upper=np.r_[upper,np.log(5000.)]
    slopes=np.array([j for j in range(len(initial)) if j%6!=0 and j<12],dtype=int)
    def residual(p):
        rows=[]
        for c in cases:
            mask=masks[c['id']];q=np.asarray(c['accepted_charge_ah'])[mask];y=np.asarray(c['charge_imbalance_ah'])[mask]
            rows.append((response(p,c['configuration'],q,family)-y)/(3*np.sqrt(mask.sum())))
        return np.r_[np.concatenate(rows),penalty*p[slopes]]
    result=least_squares(residual,initial,bounds=(lower,upper),jac='cs',loss='soft_l1',f_scale=.05,
                         max_nfev=500,ftol=1e-9,xtol=1e-9,gtol=1e-9,x_scale='jac')
    return dict(family=family,parameters=result.x.tolist(),penalty=penalty,optimizer_success=bool(result.success),evaluations=result.nfev)


def score(model,cases,masks=None):
    result={}
    for c in cases:
        q=np.asarray(c['accepted_charge_ah']);y=np.asarray(c['charge_imbalance_ah'])
        mask=q>0 if masks is None else masks[c['id']]
        if not mask.any():continue
        pred=response(model['parameters'],c['configuration'],q,model['family']);e=pred-y
        result[c['id']]=dict(split=c['split'],rmse_ah=float(np.sqrt(np.mean(e[mask]**2))),max_abs_ah=float(np.max(abs(e[mask]))),
            measured_final_ah=float(y[-1]),predicted_final_ah=float(pred[-1]),
            maximum_charge_loss_fraction=float(np.max(pred[mask]/q[mask])))
    return result


def run(source,output):
    output.mkdir(parents=True,exist_ok=False)
    data=json.loads(source.read_text());cases=[dict(c,id=name) for name,c in data['cases'].items()]
    training=[c for c in cases if c['split']=='fit']
    masks={c['id']:(np.arange(len(c['accepted_charge_ah']))%3!=2)&(np.asarray(c['accepted_charge_ah'])>0) for c in training}
    check={c['id']:(np.arange(len(c['accepted_charge_ah']))%3==2) for c in training}
    (output/'source.py').write_text(Path(__file__).read_text())
    history=[];choice=None
    status=dict(kind='charge_balance',run=output.name,model='lg-inr18650hg2',status='running',stage='Warm charge deficit: robust fit on training cells only',cases=[],
                holdout='All previously viewed holdout cells/conditions excluded from parameter and family selection; no final files opened')
    save(output/'status.json',status)
    for family in ('linear','log_linear'):
        for penalty in (.005,.02,.08):
            model=fit(training,family,penalty,masks)
            scores=score(model,training,check)
            value=float(np.median([s['rmse_ah'] for s in scores.values()]))
            history.append(dict(family=family,penalty=penalty,fit_missing_block_median_rmse_ah=value,optimizer_success=model['optimizer_success']))
            save(output/'selection.json',history);print(history[-1],flush=True)
            if model['optimizer_success'] and (choice is None or value<choice[0]):choice=(value,model)
    if choice is None:raise ValueError('No converged candidate')
    _,seed=choice;full={c['id']:np.asarray(c['accepted_charge_ah'])>0 for c in training}
    model=fit(training,seed['family'],seed['penalty'],full,np.asarray(seed['parameters']))
    if not model['optimizer_success']:raise ValueError('Final fit did not converge')
    model.update(model_id='lg-inr18650hg2',qualification='candidate',native_installed=False,
        feature_names=['1','(Tnominal-25)/15','log(Icharge)/log(3)','log(abs(Idischarge))/log(3)','(Vmin-2.5)/.749','(Vmax-4.092)/.108'],
        source=str(source),source_sha256=digest(source),training_cells=[c['id'] for c in training],final_validation_opened=False,
        equation='L(Q)=b*Q' if seed['family']=='linear' else 'L(Q)=a*tau*log(1+Q/tau)+b*Q; log(a)=F*pa, log(b)=F*pb',
        units='Q and L in Ah; tau in accepted Ah; L is net unreturned charge between empty checkups',
        loss='soft_l1, f_scale=.05 on per-cell normalized residual; no discarded cells or points',
        selection='Median per-cell RMSE on every third observation of training cells; development outcomes not used',
        scope='Warm 25/40 C fixed KIT cycling protocols; empirical typical charge deficit',
        limits=['Negative/sudden source counter changes and cell-specific late charge loss remain in residuals',
                'Not an identified microscopic charge reaction or heat source; capacity retention remains a separate observation',
                'Counter rounding .01 Ah, measurement offset and endpoint differences are unresolved',
                'No calendar loss added; no charge-state clamp or reset authorized by this fit'])
    reports=score(model,cases);aggregate={}
    for split in sorted({c['split'] for c in cases}):
        selected=[r for r in reports.values() if r['split']==split]
        aggregate[split]=dict(median_rmse_ah=float(np.median([r['rmse_ah'] for r in selected])),
                             mean_rmse_ah=float(np.mean([r['rmse_ah'] for r in selected])),worst_rmse_ah=max(r['rmse_ah'] for r in selected))
    curves=[]
    for c in cases:
        q=np.asarray(c['accepted_charge_ah']);pred=response(model['parameters'],c['configuration'],q,model['family'])
        curves.append(dict(id=c['id'],split=c['split'],accepted_charge_ah=q.tolist(),measured_loss_ah=c['charge_imbalance_ah'],
                           predicted_loss_ah=pred.tolist(),rmse_ah=reports[c['id']]['rmse_ah']))
    save(output/'frozen-candidate.json',model);save(output/'report.json',dict(cases=reports,aggregate=aggregate))
    status.update(status='candidate fit complete',cases=curves,assessment='Typical charge deficit, not microscopic reaction heat. All anomalous tails remain visible.')
    save(output/'status.json',status);print(json.dumps(aggregate,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();run(a.source,a.output)
