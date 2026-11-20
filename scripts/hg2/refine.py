"""HG2 model comparison with chronological selection and fresh condition checks.

All outputs are candidates. This command never modifies native material profiles.
"""
import argparse
import json
from pathlib import Path
import shutil
import time
import numpy as np
from scipy.optimize import least_squares
from .calibrate import atomic_json
from .fetch import digest
from .model import load_cases
from .response import FAMILIES, FEATURES, parameters, retention, residual, capacity_scores, features


def resistance(p, family, case, ratio):
    h=retention(p,family,case,True)
    return case['initial_resistance']/(h+ratio*(1-h))


def curves(p,family,cases,ratio=.365355575):
    out=[]
    for c in cases:
        predicted=c['initial_capacity']*retention(p,family,c)
        rp=resistance(p,family,c,ratio)
        out.append(dict(id=c['id'],split=c['split'],configuration=c['configuration'],
            days=c['days'].tolist(),nominal_charges=c['nominal_charges'].tolist(),
            measured=c['capacity'].tolist(),predicted=predicted.tolist(),error_ah=(predicted-c['capacity']).tolist(),
            pulse_days=c['pulse_days'].tolist(),measured_mohm=(1000*c['resistance']).tolist(),
            predicted_mohm=(1000*rp).tolist(),measured_1s_mohm=(1000*c['resistance_1s']).tolist()))
    return out


def run(series_path, prior_path, output, starts, families=FAMILIES, response_seed=None, exposures=None):
    output.mkdir(parents=True,exist_ok=False)
    (output/'source').mkdir()
    sources=[Path(__file__),Path(__file__).with_name('response.py'),Path(__file__).with_name('model.py'),
             Path(__file__).with_name('calibrate.py'),Path(__file__).with_name('dataset.py'),Path(__file__).with_name('exposure.py')]
    for src in sources: shutil.copy2(src,output/'source'/src.name)
    started=time.monotonic()
    state=dict(run=output.name,status='running',stage='Loading verified expanded HG2 series',
               model='Conditional capacity response candidates; NOT native R1 chemistry',
               holdout='Repeated development holdouts; no longer independent validation',
               start=0,starts=starts,evaluations=0,history=[],cases=[])
    def publish():
        state['wall_s']=time.monotonic()-started
        atomic_json(output/'status.json',state)
    publish()
    try:
        _,cases=load_cases(series_path)
        for c in cases: c['stress_features']=features(c['configuration'])
        if exposures:
            from .exposure import attach
            attach(cases,exposures,series_path)
        fit=[c for c in cases if c['split']=='fit']
        prior=json.loads(prior_path.read_text())
        policy=dict(series=str(series_path),series_sha256=digest(series_path),prior=str(prior_path),prior_sha256=digest(prior_path),
            families=families,stress_features=FEATURES,seed=19112026,starts=starts,
            selection='Fit first 70% checkups per FIT cell; choose lowest equal-cell last-30% RMSE. Then refit all FIT data.',
            caveat='Chronological subset of old fit cells was previously viewed: developmental CV, not pristine validation.',
            fresh_condition_holdouts=[],previously_viewed_condition_holdouts=[42,48,54,60],
            response_seed=str(response_seed) if response_seed else None,
            response_seed_sha256=digest(response_seed) if response_seed else None,
            exposures=str(exposures) if exposures else None,exposures_sha256=digest(exposures) if exposures else None,
            acceptance=dict(capacity_rmse_fraction=.03,maximum_cell_capacity_rmse_fraction=.05,resistance_rmse_fraction=.1),
            interpretation='Conditional surrogate only, no native chemistry/material promotion.',
            approximations=['Nominal bath and programmed currents, not measured thermal histories.',
                'Cycling calendar background uses same-temperature 50% SOC control.',
                'Positive throughput includes checkups, whose charging exposure is not separately integrated for cycling cells.',
                'Initial measured per-cell Q and R condition predictions; no fitted per-cell parameters.',
                'Temperature and voltage stress coefficients are fixture-range regressions, not universal Arrhenius coefficients.'],
            source_sha256={str(src):digest(src) for src in sources})
        if exposures:
            policy['approximations'][0]='Operation charge-weighted EOC endpoint temperatures per checkup interval; not full T(t).'
            policy['approximations'][2]='Operation/other positive charge separated; other charge approximated as full-window RT checkup.'
            policy['approximations'].append('Pulse retention interpolated between checkup predictions; no future endpoints enter capacity fit prefixes.')
        atomic_json(output/'policy.json',policy)
        rng=np.random.default_rng(policy['seed']);comparison=[]
        def optimize(family, prefix, initial=None):
            seed,lo,hi=parameters(family,prior)
            if response_seed and family in ('passivation_knee','sharper_knee'):
                inherited=json.loads(response_seed.read_text())
                if inherited['family'] not in ('passivation_knee','sharper_knee'):
                    raise ValueError('Incompatible response seed')
                n=min(len(seed),len(inherited['parameters']))
                seed[:n]=inherited['parameters'][:n]
            if initial is not None: seed=initial.copy()
            best=None
            for start in range(starts):
                state.update(stage=f'{family}: '+('chronological model selection' if prefix else 'full FIT refit'),start=start+1)
                x=seed.copy()
                if start:
                    if family=='constant': x*=np.exp(rng.normal(0,.5,len(x)))
                    else:
                        x+=rng.normal(0,.3,len(x))*(hi-lo)/24
                x=np.clip(x,lo+1e-12,hi-1e-12)
                last=[0.]
                def fun(p):
                    v=residual(p,family,fit,prefix)
                    state['evaluations']+=1
                    if time.monotonic()-last[0]>1:
                        state['cases']=curves(p,family,fit)
                        state['parameters']=dict(family=family,values=p.tolist())
                        publish();last[0]=time.monotonic()
                    return v
                result=least_squares(fun,x,bounds=(lo,hi),x_scale='jac',max_nfev=600,
                                     ftol=1e-9,xtol=1e-9,gtol=1e-9)
                score=float(np.sum(result.fun**2))
                item=dict(family=family,prefix=prefix,start=start+1,parameters=result.x.tolist(),objective=score,
                          success=bool(result.success),message=result.message,nfev=result.nfev)
                with (output/'search.jsonl').open('a') as stream:stream.write(json.dumps(item)+'\n')
                if best is None or score<best[0]: best=(score,result.x.copy())
                state['history'].append(dict(evaluation=state['evaluations'],score=np.sqrt(best[0]/len(fit))))
                publish()
            return best[1]
        for family in families:
            p=optimize(family,True)
            score=capacity_scores(p,family,fit,tail=True)
            comparison.append(dict(family=family,parameters=p.tolist(),chronological_tail=score,
                                   fit_full_diagnostic=capacity_scores(p,family,fit)))
            atomic_json(output/'comparison.json',comparison)
            print(json.dumps(comparison[-1]),flush=True)
        winner=min(comparison,key=lambda r:r['chronological_tail']['capacity_rmse_fraction'])
        family=winner['family'];p=optimize(family,False,np.array(winner['parameters']))
        def r_resid(x):
            return np.concatenate([(resistance(p,family,c,x[0])/c['initial_resistance']-c['resistance']/c['initial_resistance'])/
                                   np.sqrt(len(c['resistance'])) for c in fit if len(c['resistance'])])
        rfit=least_squares(r_resid,[prior['product_conductivity_ratio']],bounds=([.01],[1.]))
        ratio=float(rfit.x[0])
        frozen=dict(family=family,parameters=p.tolist(),product_conductivity_ratio=ratio,
                    electrical_resistance_ohm=float(np.mean([c['initial_resistance'] for c in fit])),
                    status='conditional_surrogate_not_promoted',selection=winner['chronological_tail'])
        atomic_json(output/'frozen-candidate.json',frozen)
        state.update(stage='Frozen candidate: evaluate holdouts',holdout='Repeated development holdouts; frozen before evaluation')
        publish()
        groups={role:[c for c in cases if c['split']==role] for role in ('fit','holdout_cell','holdout_condition')}
        groups['repeated_conditions_48_60']=[c for c in cases if int(c['configuration']['parameter_id']) in (48,60)]
        scores={}
        for role,subset in groups.items():
            scores[role]=capacity_scores(p,family,subset)
            errors=[np.mean(((resistance(p,family,c,ratio)-c['resistance'])/c['initial_resistance'])**2) for c in subset if len(c['resistance'])]
            scores[role]['resistance_rmse_fraction']=float(np.sqrt(np.mean(errors)))
        accepted=all(all(s[k]<=limit for k,limit in policy['acceptance'].items()) for s in scores.values())
        by_condition={}
        for pid in sorted({int(c['configuration']['parameter_id']) for c in cases}):
            by_condition[pid]=capacity_scores(p,family,[c for c in cases if int(c['configuration']['parameter_id'])==pid])
        result=dict(candidate=frozen,scores=scores,by_condition=by_condition,accepted=accepted,promoted=False,comparison=comparison)
        atomic_json(output/'result.json',result)
        state.update(status='completed',stage='Expanded conditional identification complete',cases=curves(p,family,cases,ratio),
                     parameters=frozen,scores=scores,accepted=accepted,
                     assessment='Conditional comparison only; native electrothermal/R1 qualification remains required.')
        publish();print(json.dumps(dict(scores=scores,accepted=accepted)),flush=True)
    except BaseException as error:
        state.update(status='failed',stage=str(error));publish();raise

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--series',type=Path,default=Path('data/calibration/hg2-series-002/series.json'))
    p.add_argument('--prior',type=Path,default=Path('data/calibration/hg2-fit-20261119-r1/frozen-candidate.json'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--starts',type=int,default=4)
    p.add_argument('--families',nargs='+',choices=FAMILIES,default=FAMILIES)
    p.add_argument('--response-seed',type=Path)
    p.add_argument('--exposures',type=Path)
    a=p.parse_args()
    if a.starts<1:p.error('starts must be positive')
    run(a.series,a.prior,a.output,a.starts,a.families,a.response_seed,a.exposures)
