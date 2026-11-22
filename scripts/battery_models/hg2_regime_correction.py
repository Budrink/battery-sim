"""Train-only smooth stress correction, screened by held input regimes.

This modifies an effective capacity prediction, not intrinsic reaction stocks.
No outcome from holdout cells or holdout regimes enters selection or fitting.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from hg2.analytic_aging import features
from .protocol_stock_data import load
from .protocol_stock import trajectory,qualify
from .thermal_maturation import Simulator
from .protocol_stock_campaign import scores
from .sources import save,digest


def predict(c,p):
    factor=np.exp(np.clip(c['features12']@p,-3.,3.))
    return c['capacity'][0]*np.exp(-c['hazard']*factor)


def optimize(rows,lam,initial=None):
    def residual(p):
        v=[]
        for c in rows:
            e=(predict(c,p)-c['capacity'])[1:]/np.sqrt(len(c['capacity'])-1)
            v.extend(e)
        return np.r_[v,lam*p]
    return least_squares(residual,np.zeros(12) if initial is None else initial,
        bounds=(-3.,3.),max_nfev=150,ftol=1e-8,xtol=1e-8,gtol=1e-8)


def run(output,monitor):
    output.mkdir(parents=True,exist_ok=False)
    seed=Path('data/calibration/model-hg2-stock-shrinkage-20261121-r1')
    mix=json.loads((seed/'frozen-candidate.json').read_text());stock=json.loads(Path(mix['stock_profile']).read_text())
    cases,_,evidence,scope,_=load('lg-inr18650hg2');sim=Simulator(output/'kernel',age_structured=False)
    for c in cases:
        p=stock['regime_coefficients'][c['group']];q,_=trajectory(sim,p['parameters'],c,p['reversible'])
        w=mix['weights'][c['family']] if c['split']!='holdout_condition' else 0.
        base=(1-w)*c['baseline']+w*q*c['capacity'][0]
        c['hazard']=-np.log(np.maximum(base/c['capacity'][0],1e-12))
        if c['family']=='2':c['features12']=features(c['configuration'],True)
        c['base']=base
    train=[c for c in cases if c['split']=='fit' and c['family']=='2']
    groups=list(dict.fromkeys(c['group'] for c in train));
    save(output/'plan.json',dict(seed=str(seed/'frozen-candidate.json'),seed_sha256=digest(seed/'frozen-candidate.json'),
        evidence=evidence,scope=scope,
        selection='Five fixed input-group folds; compare regularization and baseline, all selection uses fit groups only',
        prior_leakage='Previous prior and finite-stock seeds were fitted on these same training cells; folds are development diagnostics',
        equation='C=C0*exp(-Hbase*exp(Fstress*p)), Hbase=-log(Cbase/C0); one coefficient vector',
        limitation='Conditional effective capacity response; not stock kinetics, native promotion, or independent validation'))
    (output/'source.py').write_bytes(Path(__file__).read_bytes())
    state=dict(kind='calendar_capacity',model='lg-inr18650hg2',run=output.name,status='running',
        stage='Input-regime cross validation',holdout='Other cells and regimes excluded from calibration and selection',cases=[])
    if monitor:
        pending=monitor.with_suffix('.next');pending.symlink_to((output/'status.json').resolve());pending.replace(monitor)
    save(output/'status.json',state)
    folds={g:i%5 for i,g in enumerate(sorted(groups))};selection=[];best=None
    for lam in (.03,.1,.3,1.,3.,10.):
        errors=[]
        for fold in range(5):
            fitted=optimize([c for c in train if folds[c['group']]!=fold],lam)
            for c in train:
                if folds[c['group']]==fold:errors.append(np.mean((predict(c,fitted.x)[1:]-c['capacity'][1:])**2))
        score=float(np.sqrt(np.mean(errors)));selection.append(dict(penalty=lam,group_cv_rmse_ah=score))
        if best is None or score<best[0]:best=(score,lam)
        state.update(stage=f'Input-regime CV, penalty {lam:g}',evaluations=len(selection),assessment=f'CV RMS {score:.5f} Ah');save(output/'status.json',state)
        print(lam,score,flush=True)
    baseline=float(np.sqrt(np.mean([np.mean((c['base'][1:]-c['capacity'][1:])**2) for c in train])))
    # Retain original prediction if group-CV cannot improve its own fit-data baseline.
    accepted=best[0]<baseline
    result=optimize(train,best[1]) if accepted else None
    p=result.x if accepted else np.zeros(12)
    report={};curves=[]
    for c in cases:
        val=predict(c,p) if c['family']=='2' else c['base']
        report[c['id']]=dict(scores(c,val),base=scores(c,c['base']))
        curves.append(dict(id=c['id'],split=c['split'],days=c['clock'].tolist(),measured_capacity_ah=c['capacity'].tolist(),
                           predicted_capacity_ah=val.tolist(),rmse_fraction=report[c['id']]['rmse_fraction']))
    aggregate={}
    for split in sorted({c['split'] for c in cases}):
        v=[r for r in report.values() if r['split']==split]
        aggregate[split]=dict(cells=len(v),rmse_ah=float(np.sqrt(np.mean([r['rmse_ah']**2 for r in v]))),
            baseline_rmse_ah=float(np.sqrt(np.mean([r['base']['rmse_ah']**2 for r in v]))),
            max_abs_ah=max(r['max_abs_ah'] for r in v),cells_over_01ah=sum(r['rmse_ah']>.1 for r in v))
    summary=dict(selection=selection,baseline_fit_rmse_ah=baseline,selected=accepted,
                 parameters=p.tolist(),aggregate=aggregate,cases=report)
    save(output/'report.json',summary)
    save(output/'frozen-candidate.json',dict(model_id='lg-inr18650hg2',qualification='candidate',native_installed=False,
        correction='C=C0*exp(-Hbase*exp(Fstress*p)), constant cycling only',parameters=p.tolist(),
        selected=accepted,seed=str(seed/'frozen-candidate.json'),scope=scope,
        limitations=json.loads((output/'plan.json').read_text())['limitation']))
    state.update(status='completed; development screen',stage='Frozen prediction for all cells',cases=curves,assessment=json.dumps(aggregate));save(output/'status.json',state)
    print(json.dumps(dict(selected=accepted,selection=selection,baseline=baseline,aggregate=aggregate)),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('output',type=Path);ap.add_argument('--monitor',type=Path)
    a=ap.parse_args();run(a.output,a.monitor)
