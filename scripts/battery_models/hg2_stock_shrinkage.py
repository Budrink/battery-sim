"""Whole-cell shrinkage screen for HG2; no held-cell target in fitting.

The previous smooth same-model profile is an explicit prior; two population
responses are blended, which is an observational mixture, not a single-cell
microscopic reaction law. Previously inspected cells are development checks.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from .protocol_stock_data import load
from .protocol_stock import fit,trajectory,qualify
from .thermal_maturation import Simulator
from .protocol_stock_campaign import scores
from .sources import save,digest


def predict(sim,c,p):
    q,_=trajectory(sim,p['parameters'],c,p['reversible'])
    return q*c['capacity'][0]


def run(output,monitor):
    output.mkdir(parents=True,exist_ok=False)
    source=Path('data/calibration/model-all-stock-20261121-r4/lg-inr18650hg2')
    existing=json.loads((source/'frozen-candidate.json').read_text());group_models=existing['regime_coefficients']
    cases,_,evidence,scope,_=load('lg-inr18650hg2');train=[c for c in cases if c['split']=='fit']
    sim=Simulator(output/'kernel',age_structured=False);families=['1','2','3'];cv=[];started=time.monotonic()
    save(output/'plan.json',dict(source=str(source),candidate_sha256=digest(source/'frozen-candidate.json'),
        evidence=evidence,scope=scope,prior='Retained HG2 protocol prior; its historical fit included the CV cells',
        cv='Leave one fit physical cell out of finite-stock refit; other cell(s) in same input group only',
        weights='One [0,1] mixture weight per input family selected from CV; least squares with weak prior penalty',
        check='Previously viewed physical holdouts and input-regime holdouts excluded from weight fitting',
        limitations=['CV is not independent of historical prior or optimization seeds',
                     'Population mixture is an empirical conditional response, not one material kinetic law',
                     'Do not infer transient recovery or promote to native'],native_installed=False))
    (output/'source.py').write_bytes(Path(__file__).read_bytes())
    status=dict(kind='calendar_capacity',model='lg-inr18650hg2',run=output.name,status='running',
        stage='Leave-one-cell-out screening',holdout='Other physical cells/conditions excluded; historical prior already inspected',cases=[])
    def publish():save(output/'status.json',status)
    if monitor:
        pending=monitor.with_suffix('.next');pending.symlink_to((output/'status.json').resolve());pending.replace(monitor)
    publish()
    keys=list(dict.fromkeys(c['group'] for c in train));done=0
    for key in keys:
        subset=[c for c in train if c['group']==key]
        if len(subset)<2:continue
        seed=group_models[key]
        for held in subset:
            others=[c for c in subset if c is not held]
            limit=20. if held['family']=='1' else 1.
            fitted=fit(sim,others,seed['parameters'],reversible=seed['reversible'],fresh_limit=limit,max_nfev=100)
            if fitted['objective']>.01:
                alternate=fit(sim,others,[-1.,6.,-4.,2.],fresh_limit=limit,max_nfev=100)
                if alternate['objective']<fitted['objective']:fitted=alternate
            value=predict(sim,held,fitted)
            cv.append(dict(id=held['id'],family=held['family'],group=key,
                           measured=held['capacity'].tolist(),prior=held['baseline'].tolist(),
                           stock=value.tolist(),trained=[c['id'] for c in others],seed=fitted))
            done+=1
        status.update(stage=f'Cross-validation {done} physical cells; {key}',evaluations=done,
                      wall_s=time.monotonic()-started)
        publish();save(output/'cv-prefix.json',cv)
        print('groups',len(set(v['group'] for v in cv)),'cells',done,flush=True)
    weights={};diagnostics={}
    for fam in families:
        rows=[c for c in cv if c['family']==fam];num=den=0.;prior_score=[]
        for c in rows:
            target=np.asarray(c['measured'])[1:];base=np.asarray(c['prior'])[1:];delta=np.asarray(c['stock'])[1:]-base
            norm=len(target);num+=float(delta@(target-base))/norm;den+=float(delta@delta)/norm
            prior_score.append(float(np.mean((base-target)**2)))
        # Small empirical prior to zero stock weight protects sparse families.
        penalty=.05*sum(prior_score)
        weights[fam]=float(np.clip(num/(den+penalty),0,1)) if den else 0.
        diagnostics[fam]=dict(cells=len(rows),numerator=num,denominator=den,penalty=penalty,weight=weights[fam])
    save(output/'cross-validation.json',dict(weights=weights,diagnostics=diagnostics,cases=cv))
    rows={};curves=[];numeric={}
    for c in cases:
        candidate=group_models[c['group']];q=predict(sim,c,candidate);w=weights[c['family']]
        # Unseen regimes were distilled from prior; return prior directly.
        if c['split']=='holdout_condition':w=0.
        value=(1-w)*c['baseline']+w*q
        r=scores(c,value);r.update(prior=scores(c,c['baseline']),stock=scores(c,q),weight=w);rows[c['id']]=r
        numeric[c['id']]=qualify(sim,candidate,c)
        curves.append(dict(id=c['id'],split=c['split'],days=c['clock'].tolist(),
                           measured_capacity_ah=c['capacity'].tolist(),predicted_capacity_ah=value.tolist(),
                           rmse_fraction=r['rmse_fraction']))
    aggregate={}
    for split in sorted({c['split'] for c in cases}):
        v=[x for x in rows.values() if x['split']==split]
        aggregate[split]=dict(cells=len(v),rmse_ah=float(np.sqrt(np.mean([x['rmse_ah']**2 for x in v]))),
            prior_rmse_ah=float(np.sqrt(np.mean([x['prior']['rmse_ah']**2 for x in v]))),
            stock_rmse_ah=float(np.sqrt(np.mean([x['stock']['rmse_ah']**2 for x in v]))),
            cells_over_01ah=sum(x['rmse_ah']>.1 for x in v),max_abs_ah=max(x['max_abs_ah'] for x in v))
    report=dict(aggregate=aggregate,cases=rows,weights=weights,
        numerical_checks_passed=all(v['passed'] for v in numeric.values()),
        qualification='candidate; empirical mixture; not independent validation')
    save(output/'report.json',report);save(output/'numerics.json',numeric)
    save(output/'frozen-candidate.json',dict(model_id='lg-inr18650hg2',qualification='candidate',native_installed=False,
        prior_profile='examples/battery-models/lg-inr18650hg2-v1.json',prior_sha256=digest(Path('examples/battery-models/lg-inr18650hg2-v1.json')),
        stock_profile='examples/battery-models/lg-inr18650hg2-protocol-stock-research-v1.json',
        stock_sha256=digest(Path('examples/battery-models/lg-inr18650hg2-protocol-stock-research-v1.json')),
        weights=weights,rule='Q=(1-w_family)*Qprior+w_family*Qstock; held input regimes w=0',
        scope=scope,report=str(output/'report.json'),limits=json.loads((output/'plan.json').read_text())['limitations']))
    status.update(status='completed; empirical research candidate',stage='Whole-cell checks; no native promotion',
                  cases=curves,assessment=json.dumps(aggregate),wall_s=time.monotonic()-started);publish()
    print(json.dumps(dict(weights=weights,aggregate=aggregate)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--monitor',type=Path)
    a=p.parse_args();run(a.output,a.monitor)
