"""Monotone empirical HG2 capacity surface, not an inferred reaction mechanism.

Integrated nonnegative linear-spline slopes in measured positive throughput;
Gaussian partition of unity in programmed T, currents and voltage limits.
No cell ID enters prediction. Nominal bath T is a fixture input, NOT core T.
Calendar storage, changing duty cycles and thermal runaway are outside scope.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear

from .calibrate import atomic_json
from .model import load_cases
from .thermal_series import digest

KNOTS = np.array([0.,10.,30.,60.,100.,160.,250.,400.,650.,1000.,1500.,2200.,3200.,4500.])


def stress(cfg):
    return np.array([(float(cfg['age_temp'])-25)/15,
                     np.log(float(cfg['I_chg_max_cyc_A']))/np.log(3),
                     np.log(abs(float(cfg['I_dischg_max_cyc_A'])))/np.log(3),
                     (float(cfg['V_min_cyc_V'])-2.5)/.749,
                     (float(cfg['V_max_cyc_V'])-4.092)/.108])


def basis(q,knots=KNOTS):
    """Piecewise-linear cumulative hazard, constant final slope extrapolation."""
    q=np.asarray(q)
    if np.any(~np.isfinite(q)) or np.any(q<0):raise ValueError('Invalid throughput')
    x=np.clip((q[...,None]-knots[:-1])/np.diff(knots),0.,1.)
    x[...,-1]=np.maximum((q-knots[-2])/np.diff(knots)[-1],0.)
    return x


def weights(s,centers,width):
    logits=-np.sum(((centers-s)/np.asarray(width))**2,axis=1)/2
    w=np.exp(logits-logits.max())
    return w/w.sum()


def design(c,centers,width,q=None,knots=KNOTS):
    b=basis(c['nominal_charges'] if q is None else q,knots)
    return np.einsum('j,nk->njk',weights(stress(c['configuration']),centers,width),b).reshape(len(b),-1)


def fit(cases,width,penalty,masks=None):
    # Centers depend on programmed inputs only; no individual cell coefficients.
    centers=np.unique([stress(c['configuration']) for c in cases],axis=0)
    a=[];y=[]
    for c in cases:
        mask=(c['days']>0) if masks is None else masks[c['id']]
        a.append(design(c,centers,width)[mask]/np.sqrt(mask.sum()))
        y.append(-np.log(c['capacity'][mask]/c['initial_capacity'])/np.sqrt(mask.sum()))
    # Weak curvature penalty on actual slopes, normalized to 100 nominal charges.
    d=np.diff(np.eye(len(KNOTS)-1)/np.diff(KNOTS)[:,None],axis=0)*100.
    reg=np.kron(np.eye(len(centers)),d)*penalty
    aa=np.vstack([*a,reg]);yy=np.r_[np.concatenate(y),np.zeros(len(reg))]
    upper=np.full((len(centers),len(KNOTS)-1),np.inf)
    # Fresh full nominal charge loses <=0.1%; retained from existing policy.
    upper[:,0]=-np.log(.999)*np.diff(KNOTS)[0]
    result=lsq_linear(aa,yy,bounds=(0.,upper.ravel()),method='bvls',tol=1e-10,max_iter=300)
    if not result.success:raise RuntimeError(result.message)
    return dict(centers=centers.tolist(),coefficients=result.x.tolist(),width=width,penalty=penalty,
                knots=KNOTS.tolist(),training_cells=[c['id'] for c in cases])


def predict(model,c,q=None):
    h=design(c,np.array(model['centers']),model['width'],q,np.array(model['knots']))@np.array(model['coefficients'])
    return np.exp(-h)


def scores(model,cases,masks=None):
    rows={}
    for c in cases:
        mask=(c['days']>0) if masks is None else masks[c['id']]
        if not mask.any():continue
        e=(predict(model,c)-c['capacity']/c['initial_capacity'])[mask]
        rows[c['id']]=dict(split=c['split'],rmse_fraction=float(np.sqrt(np.mean(e*e))),max_fraction=float(max(abs(e))))
    return dict(cases=rows,aggregate={role:float(np.sqrt(np.mean([v['rmse_fraction']**2 for v in rows.values() if v['split']==role])))
                                    for role in {v['split'] for v in rows.values()}})


def curves(model,cases):
    result=[]
    for c in cases:
        pred=predict(model,c)*c['initial_capacity'];err=pred-c['capacity']
        result.append(dict(id=c['id'],split=c['split'],configuration=c['configuration'],days=c['days'].tolist(),
            nominal_charges=c['nominal_charges'].tolist(),measured=c['capacity'].tolist(),predicted=pred.tolist(),
            error_ah=err.tolist(),capacity_rmse_ah=float(np.sqrt(np.mean(err[1:]**2))),
            pulse_days=[],measured_mohm=[],predicted_mohm=[],measured_1s_mohm=[],resistance_rmse_mohm=0.))
    return result


def run(series,output,seed=None,group_selection=False):
    output.mkdir(parents=True,exist_ok=False)
    _,catalog=load_cases(series)
    cases=[c for c in catalog if c['configuration']['age_type']=='2']
    training=[c for c in cases if c['split']=='fit']
    state=dict(status='running',stage='Monotone empirical throughput/stress surface',run=output.name,cases=[],evaluations=0,
        model='C/C0=exp(-H(Q,Tbath,Icharge,Idischarge,Vmin,Vmax)); nonnegative spline increments',
        holdout='Fit-cell interleaved observations select smoothing; other cells/conditions excluded')
    atomic_json(output/'status.json',state)
    # Select approximation smoothness with missing observations, not training error.
    masks={c['id']:(np.arange(len(c['days']))%3!=2)&(c['days']>0) for c in training}
    checks={c['id']:(np.arange(len(c['days']))%3==2) for c in training}
    history=[];best=None
    proposals=[(w,p) for w in (.15,.35,.7,1.4) for p in (.003,.03,.3)]
    if seed:
        previous=json.loads(seed.read_text())
        proposals.insert(0,(previous['width'],previous['penalty']))
    if group_selection:
        rng=np.random.default_rng(193)
        proposals += [(np.exp(rng.uniform(np.log(.18),np.log(1.5),5)).tolist(),p)
                      for p in (.03,.1,.3) for _ in range(6)]
        groups=sorted({c['configuration']['parameter_id'] for c in training})
        rng.shuffle(groups)
        folds={g:i%4 for i,g in enumerate(groups)}
    for width,penalty in proposals:
        model=fit(training,width,penalty,masks)
        validation=scores(model,training,checks)['aggregate']['fit']
        selection=validation
        group_error=None
        if group_selection:
            errors=[]
            for fold in range(4):
                subset=[c for c in training if folds[c['configuration']['parameter_id']]!=fold]
                held=[c for c in training if folds[c['configuration']['parameter_id']]==fold]
                check=scores(fit(subset,width,penalty),held)
                errors.extend(v['rmse_fraction']**2 for v in check['cases'].values())
            group_error=float(np.sqrt(np.mean(errors)))
            selection=float(np.sqrt((validation**2+group_error**2)/2))
        history.append(dict(width=width,penalty=penalty,interleaved_rmse_fraction=validation,
                            regime_cv_rmse_fraction=group_error,selection_score=selection))
        print(json.dumps(history[-1]),flush=True)
        if best is None or selection<best[0]:
            best=(selection,width,penalty)
            state.update(evaluations=len(history),cases=curves(model,training),assessment=f'Internal missing-point RMSE {validation:.4f}')
            atomic_json(output/'status.json',state)
    model=fit(training,*best[1:]);report=scores(model,cases)
    # Separate forward test: refit on first 70% of each fit cell, same smoothness.
    prefix={c['id']:(c['days']<=.7*c['days'][-1])&(c['days']>0) for c in training}
    tail={c['id']:(c['days']>.7*c['days'][-1]) for c in training}
    early=fit(training,*best[1:],prefix)
    report.update(selection=history,temporal_forward=scores(early,training,tail),calibration_complete=False,
        scope='Empirical fixed cycling-regime response; bath setpoint input. Not core-temperature kinetics, calendar separation, or native implementation.',
        thermal_prior='examples/calibration/hg2-kit-cycle-heat-candidate-20261119-r3.json; unchanged',
        previous_baseline='data/calibration/hg2-lifetime-aging-20261119-r4/report.json',
        temporal_check_limit='Prefix coefficients refitted, but smoothness chosen on full fit histories; diagnostic, not nested prospective validation.')
    model.update(status='empirical candidate, not promoted',fresh_cycle_loss_limit=.001,scope=report['scope'])
    atomic_json(output/'frozen-candidate.json',model)
    atomic_json(output/'prefix-candidate.json',early)
    atomic_json(output/'report.json',report)
    state.update(status='empirical candidate evaluated',stage='Frozen approximation: other cells, other regimes, future observations checked',
        cases=curves(model,cases),parameters=model,assessment=str(report['aggregate']),evaluations=len(history),
        holdout='Development checks; repeatedly inspected dataset, not untouched external validation')
    atomic_json(output/'status.json',state)
    atomic_json(output/'provenance.json',dict(sha256={str(p):digest(p) for p in (series,Path(__file__))},
                previous_candidate=str(seed) if seed else None,group_selection=group_selection))
    print(json.dumps(dict(aggregate=report['aggregate'],temporal_forward=report['temporal_forward']['aggregate']),indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('series',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--seed',type=Path);p.add_argument('--group-selection',action='store_true')
    a=p.parse_args();run(a.series,a.output,a.seed,a.group_selection)
