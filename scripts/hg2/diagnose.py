"""Fit-only diagnostic: can a single charge-aging coefficient span HG2 regimes?

Does not alter the frozen common candidate or reevaluate/tune on holdouts.
Per-condition coefficients are diagnostic, not individual-cell material profiles.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from .model import load_cases, healthy, EPSILON_MAX, PARAMETER_NAMES
from .calibrate import atomic_json


def diagnose(run):
    policy=json.loads((run/'policy.json').read_text())
    _,cases=load_cases(Path(policy['series']))
    frozen=json.loads((run/'frozen-candidate.json').read_text())
    parameters=np.array([frozen['charge_degradation_per_nominal_charge'],
                         *[frozen['calendar_hazard_per_day'][k] for k in PARAMETER_NAMES[1:]]])
    fit=[c for c in cases if c['split']=='fit']
    results=dict(scope='fit-only conditional diagnostic; NOT a promoted material law',
                 calendar=[],cycling=[],no_holdout_refit=True)
    for group in range(4):
        subset=[c for c in fit if c['configuration']['age_type']=='1' and c['group']==group]
        def residual(value):
            p=parameters.copy();p[1+group]=value[0]
            return np.concatenate([(healthy(p,c)[1:]-c['capacity'][1:]/c['initial_capacity']) /
                                   np.sqrt(len(c['capacity'])-1) for c in subset])
        fit_rate=least_squares(residual,[parameters[1+group]],bounds=([0],[.005]))
        parameters[1+group]=fit_rate.x[0]
        results['calendar'].append(dict(group=PARAMETER_NAMES[group+1],hazard_per_day=float(fit_rate.x[0]),
            capacity_rmse_fraction=float(np.sqrt(np.sum(fit_rate.fun**2)/len(subset)))))
    predictions={}
    for parameter_id in sorted({int(c['configuration']['parameter_id']) for c in fit if c['configuration']['age_type']=='2'}):
        subset=[c for c in fit if int(c['configuration']['parameter_id'])==parameter_id]
        def residual(value):
            p=parameters.copy();p[0]=value[0]
            return np.concatenate([(healthy(p,c)[1:]-c['capacity'][1:]/c['initial_capacity']) /
                                   np.sqrt(len(c['capacity'])-1) for c in subset])
        optimum=least_squares(residual,[parameters[0]],bounds=([0],[EPSILON_MAX]))
        p=parameters.copy();p[0]=optimum.x[0]
        results['cycling'].append(dict(parameter_id=parameter_id,configuration=subset[0]['configuration'],
            epsilon=float(p[0]),loss_per_nominal_charge=-float(np.expm1(-p[0])),
            capacity_rmse_fraction=float(np.sqrt(np.sum(optimum.fun**2)/len(subset))),
            cells=[c['id'] for c in subset]))
        for c in subset:predictions[c['id']]=(healthy(p,c)*c['initial_capacity']).tolist()
    atomic_json(run/'regime-diagnostics.json',results)
    state=json.loads((run/'status.json').read_text())
    state['diagnostics']=results
    state['stage']='Common-law fit and fit-only regime diagnostics complete'
    for c in state['cases']:
        if c['id'] in predictions:c['diagnostic_capacity']=predictions[c['id']]
    atomic_json(run/'status.json',state)
    print(json.dumps(results,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    diagnose(p.parse_args().run)
