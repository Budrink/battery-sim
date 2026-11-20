"""Run reproducible multi-start HG2 identification with atomic GUI telemetry.

No native JSON is mutated or promoted. Holdouts are evaluated only after freezing
all fitted parameters. First-stage calendar rates are fixture-conditioned nuisance
terms; this run does not calibrate high-T chemistry or gas/thermal geometry.
"""
import argparse
import json
import os
from pathlib import Path
import time
import traceback
import numpy as np
from scipy.optimize import least_squares
from .model import (load_cases, capacity_residuals, resistance_residuals, curves,
                    PARAMETER_NAMES, EPSILON_MAX)
from .fetch import digest


def atomic_json(path, value):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def run(series_path, output, starts=12):
    output.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    state=dict(status='running', stage='Loading checked HG2 observations', evaluations=0, start=0,
               starts=starts, run=output.name, model='Finite R1 healthy-stock law; capacity proxy; conditional calendar rates',
               holdout='sealed until parameters are frozen', history=[], cases=[])
    def publish():
        state['wall_s']=time.monotonic()-started
        atomic_json(output/'status.json',state)
    publish()
    try:
        series,cases=load_cases(series_path)
        fit=[c for c in cases if c['split']=='fit']
        # Common fresh-cell ohmic seed from FIT cells only, at RT and 50% SOC.
        r0=float(np.mean([c['initial_resistance'] for c in fit]))
        policy=dict(series=str(series_path),series_sha256=digest(series_path),
            seed=1902026,starts=starts,fit_cells=[c['id'] for c in fit],
            parameter_names=PARAMETER_NAMES,
            bounds=dict(epsilon=[0,EPSILON_MAX],calendar_per_day=[0,.005],product_conductivity_ratio=[.01,1.]),
            acceptance=dict(capacity_rmse_relative_to_initial=.03,maximum_cell_rmse_relative_to_initial=.05,
                            resistance_rmse_relative_to_initial=.1),
            interpretation='Conditional R1 capacity-retention proxy; no Arrhenius fit or calibrated TR propensity',
            approximations=['Cycling calendar background uses same-temperature 50% SOC control.',
                            'Nominal bath conditions classify calendar rates; no inferred measured T(t).',
                            'Pulse throughput is interpolated between surrounding capacity checks only.',
                            'Measured initial per-cell capacity/resistance are conditioning observations.'],
            source_sha256={str(p):digest(p) for p in [Path(__file__),Path(__file__).with_name('model.py')]})
        atomic_json(output/'policy.json',policy)
        best=[float('inf'),None]
        rng=np.random.default_rng(policy['seed'])
        upper=np.array([EPSILON_MAX,.005,.005,.005,.005])
        for start in range(starts):
            state.update(stage='Joint calendar + charge aging: multi-start fit', start=start+1)
            initial=np.array([1e-4,1e-4,2e-4,2e-4,4e-4]) if start==0 else np.exp(rng.uniform(np.log(1e-6),np.log(upper*.9)))
            def residual(parameters):
                values=capacity_residuals(parameters,cases)
                score=float(np.sqrt(np.mean(values**2)*len(values)/len(fit)))
                state['evaluations']+=1
                improved=score < best[0]-1e-12
                if improved:
                    best[:]=[score,parameters.copy()]
                    state['parameters']=dict(zip(PARAMETER_NAMES,map(float,parameters)))
                    state['capacity_fit_rmse_fraction']=score
                    state['cases']=curves(parameters,.2,cases)
                    state['history'].append(dict(evaluation=state['evaluations'],score=score))
                    with (output/'search.jsonl').open('a') as log:
                        log.write(json.dumps(dict(evaluation=state['evaluations'],start=start+1,score=score,
                                                  parameters=state['parameters']))+'\n')
                if improved or state['evaluations']%30==0:
                    publish()
                return values
            result=least_squares(residual,initial,bounds=(np.zeros(5),upper),x_scale='jac',
                                 ftol=1e-11,xtol=1e-11,gtol=1e-11,max_nfev=300)
            atomic_json(output/f'start-{start+1:03d}.json',dict(parameters=dict(zip(PARAMETER_NAMES,result.x.tolist())),
                         objective=float(np.sum(result.fun**2)),success=bool(result.success),message=result.message,nfev=result.nfev))
        parameters=best[1]
        state['stage']='Fit resistance aging from RT 50% SOC pulses'
        publish()
        resistance=least_squares(lambda x:resistance_residuals(x,parameters,cases),[.2],bounds=([.01],[1.]),
                                 ftol=1e-12,xtol=1e-12,gtol=1e-12)
        ratio=float(resistance.x[0])
        frozen=dict(status='candidate_not_promoted',charge_degradation_per_nominal_charge=float(parameters[0]),
                    calendar_hazard_per_day=dict(zip(PARAMETER_NAMES[1:],map(float,parameters[1:]))),
                    electrical_resistance_ohm=r0,product_conductivity_ratio=ratio,
                    loss_per_nominal_positive_charge=-float(np.expm1(-parameters[0])),
                    scope='KIT HG2 conditional capacity/resistance; not a native high-temperature material profile')
        atomic_json(output/'frozen-candidate.json',frozen)
        state.update(stage='Evaluate frozen parameters on held-out cells and conditions',holdout='unsealed after frozen-candidate.json')
        publish()
        all_curves=curves(parameters,ratio,cases,True)
        scores={}
        for role in ('fit','holdout_cell','holdout_condition'):
            subset=[(c,v) for c,v in zip(cases,all_curves) if c['split']==role]
            cap_errors=[v['capacity_rmse_ah']/c['initial_capacity'] for c,v in subset]
            r_errors=[v['resistance_rmse_mohm']/1000/c['initial_resistance'] for c,v in subset]
            scores[role]=dict(cells=len(subset),capacity_rmse_fraction=float(np.sqrt(np.mean(np.square(cap_errors)))),
                              maximum_cell_capacity_rmse_fraction=max(cap_errors),
                              resistance_rmse_fraction=float(np.sqrt(np.mean(np.square(r_errors)))))
        thresholds=policy['acceptance']
        accepted=all(s['capacity_rmse_fraction']<=thresholds['capacity_rmse_relative_to_initial'] and
                     s['maximum_cell_capacity_rmse_fraction']<=thresholds['maximum_cell_rmse_relative_to_initial'] and
                     s['resistance_rmse_fraction']<=thresholds['resistance_rmse_relative_to_initial'] for s in scores.values())
        state.update(status='completed',stage='First identification pass complete',parameters=frozen,
                     cases=all_curves,scores=scores,accepted=accepted,
                     assessment='Within first-stage limits; candidate requires further physical qualification' if accepted else
                                'Current common law fails first-stage limits; inspect residuals before changing physics')
        publish()
        atomic_json(output/'result.json',dict(candidate=frozen,scores=scores,accepted=accepted,
                    evaluations=state['evaluations'],wall_s=state['wall_s'],promoted=False))
        print(json.dumps(dict(run=str(output),scores=scores,accepted=accepted),indent=2),flush=True)
    except BaseException as error:
        state.update(status='failed',stage=str(error));publish();raise

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--series',type=Path,default=Path('data/calibration/hg2-series-001/series.json'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--starts',type=int,default=12)
    a=p.parse_args()
    if a.starts<1:p.error('--starts must be positive')
    run(a.series,a.output,a.starts)
