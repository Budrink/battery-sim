"""Constrain protected-stock fits with paired discharges and rest recovery."""
import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np

from .protected_access_fast import Simulator
from .protected_access_fit import curve,plot_curves
from .repeat_access_data import load,contrast_residual,contrast_errors,first_prediction
from .reversible_aging_pair import fit,recovery_intervals
from .sources import save,digest
from .state_aging_pair import CELLS

SEED=Path('data/calibration/model-ncr-protected-access-20261120-r2')


def scores(case,result,start=0):
    e=result['prediction'][start:]-case['capacity'][start:]/case['capacity'][0]
    delta=contrast_errors(case,result)[start:]
    return dict(capacity_rmse_pp=float(np.sqrt(np.mean(e*e))*100),
        repeat_rmse_pp=float(np.sqrt(np.mean(delta*delta))*100),
        joint_rmse_pp=float(np.sqrt(np.mean(e*e)+np.mean(delta*delta))*100))


def run(output,inputs,prefix_run=None,diagnostic_weight=None,weights=None):
    output.mkdir(parents=True,exist_ok=False)
    old=json.loads((SEED/'frozen-candidate.json').read_text())
    old_prefix=json.loads((SEED/'selection.json').read_text())['parameters']
    other_seed=Path('data/calibration/model-ncr-protected-access-20261120-r1/frozen-candidate.json')
    plan=dict(fit_cells=['2_117','2_079'],development_cells=['2_118','2_081'],final_opened=False,
        input_cache=str(inputs),input_manifest_sha256=digest(inputs/'manifest.json'),
        retained_seed=str(SEED/'frozen-candidate.json'),retained_seed_sha256=digest(SEED/'frozen-candidate.json'),
        alternate_full_seed=str(other_seed),alternate_full_seed_sha256=digest(other_seed),
        law=old['plan']['law'],new_physical_parameters=0,kappa_upper=10000.,damage_dependent_blocking=True,
        repeat_weights=[0.,1.,4.] if weights is None else weights,selection='Last25% of training pairs: equal normalized capacity MSE plus pair-difference MSE. All members of held-out pairs excluded from prefix fit.',
        objective='Prior capacity RMS plus input-selected long-rest contrasts plus weighted paired first/second discharge differences; correlated observations, not statistical likelihood.',
        roles='Previously exposed research/development cells. No independent final validation.',
        observation='Capacity is an accessible-stock proxy at each discharge endpoint. No closed voltage-cutoff or thermal model is inferred.',
        reused_prefix_run=str(prefix_run) if prefix_run else None,diagnostic_weight=diagnostic_weight,
        native_installed=False)
    if prefix_run:
        previous_plan=json.loads((prefix_run/'plan.json').read_text())
        if previous_plan['input_manifest_sha256']!=plan['input_manifest_sha256']:
            raise ValueError('Cannot reuse prefix parameters/scores from different inputs')
        plan['reused_selection_sha256']=digest(prefix_run/'selection.json')
    save(output/'plan.json',plan)
    for name in ('repeat_access_fit.py','repeat_access_data.py','protected_access_fast.py',
                 'protected_access.py','reversible_aging_pair.py','state_aging_pair.py'):
        shutil.copyfile(Path(__file__).with_name(name),output/name)
    simulator=Simulator(output/'kernel')
    train=[load(inputs,cell) for cell in plan['fit_cells']]
    for c in train:
        if digest(Path(c['raw']))!=c['raw_sha256']:raise ValueError('Raw source changed')
    status=dict(kind='calendar_capacity',model='panasonic-ncr18650b',run=output.name,status='running',
        stage='Capacity + repeat differences + rest recovery; training117/079 only',holdout=plan['roles'],cases=[])
    status['cases']=[curve(c,simulator(old['parameters'],c),'previous-protected') for c in train]
    save(output/'status.json',status)
    attempts=[];selection=[]
    if prefix_run:selection=json.loads((prefix_run/'selection.json').read_text())['families']
    retained_weights={row['weight'] for row in selection}
    for weight in (w for w in plan['repeat_weights'] if w not in retained_weights):
        callback=lambda c,result,stop:contrast_residual(c,result,stop,weight)
        choices=[]
        for number,seed in enumerate((old_prefix,old['parameters'])):
            def progress(calls,error):
                print('prefix',weight,number,calls,error,flush=True)
                status['stage']=f'Prefix fit: repeat weight{weight:g}, seed{number}, calls{calls}, objective{error:.5g}'
                save(output/'status.json',status)
            p,info=fit(train,seed,True,True,progress,simulator=simulator,kappa_upper=10000.,max_nfev=500,extra_residual=callback)
            row=dict(weight=weight,prefix=True,seed=number,parameters=p.tolist(),optimizer=info)
            attempts.append(row);choices.append(row);save(output/'attempts.json',attempts)
            print('fit_complete',json.dumps(row),flush=True)
        best=min(choices,key=lambda row:row['optimizer']['cost'])
        validation=[scores(c,simulator(best['parameters'],c),int(.75*len(c['days']))) for c in train]
        summary={key:float(np.sqrt(np.mean([row[key]**2 for row in validation]))) for key in validation[0]}
        selection.append(dict(weight=weight,parameters=best['parameters'],forecast=summary,optimizer=best['optimizer']))
        save(output/'selection-progress.json',selection)
        print('selection',json.dumps(selection[-1]),flush=True)
        status['cases']=[curve(c,simulator(best['parameters'],c),f'prefix-weight{weight:g}') for c in train]
        save(output/'status.json',status)
    winner=min(selection,key=lambda row:row['forecast']['joint_rmse_pp'])
    automatic_weight=winner['weight']
    if diagnostic_weight is not None:
        winner=next(row for row in selection if row['weight']==diagnostic_weight)
    save(output/'selection.json',dict(selected_weight=winner['weight'],families=selection,
        automatic_weight=automatic_weight,diagnostic_override=diagnostic_weight is not None,
        criterion=plan['selection'],uses_other_cell_targets=False))
    weight=winner['weight'];full=[]
    callback=lambda c,result,stop:contrast_residual(c,result,stop,weight)
    seeds=[winner['parameters'],old['parameters'],json.loads(other_seed.read_text())['parameters']]
    for number,seed in enumerate(seeds):
        def progress(calls,error):
            print('full',number,calls,error,flush=True)
            status['stage']=f'Full fit weight{weight:g}, seed{number}, calls{calls}, objective{error:.5g}'
            save(output/'status.json',status)
        p,info=fit(train,seed,True,False,progress,simulator=simulator,kappa_upper=10000.,max_nfev=500,extra_residual=callback)
        row=dict(weight=weight,prefix=False,seed=number,parameters=p.tolist(),optimizer=info,
            final_damage={c['id']:float(simulator(p,c)['damage'][-1]) for c in train})
        attempts.append(row);full.append(row);save(output/'attempts.json',attempts)
        print('fit_complete',json.dumps(row),flush=True)
    best=min(full,key=lambda row:row['optimizer']['cost']);p=best['parameters']
    frozen=dict(parameters=p,coefficients=dict(a=math.exp(p[0]),b=math.exp(p[1]),d0=math.exp(p[2]),
        beta=p[3],kappa=math.exp(p[4]),tau_days=math.exp(p[5])),plan=plan,selected_weight=weight,
        optimizer=best['optimizer'],qualification='research candidate; experimental transfer must be checked')
    save(output/'frozen-candidate.json',frozen)
    reports=[];curves=[];states={}
    for _,cell,_ in CELLS:
        c=load(inputs,cell)
        if digest(Path(c['raw']))!=c['raw_sha256']:raise ValueError('Raw source changed')
        result=simulator(p,c);previous=simulator(old['parameters'],c)
        first=first_prediction(c,result)*c['capacity'][0]
        second=result['prediction']*c['capacity'][0]
        report=dict(id=cell,split=c['split'],new=scores(c,result),previous=scores(c,previous),
            final_measured_ah=float(c['capacity'][-1]),final_predicted_ah=float(second[-1]),
            final_damage=float(result['damage'][-1]),final_blocked_stock=float(result['blocked_stock'][-1]),
            implied_initial_capacity_ah=float(c['capacity'][0]/result['available'][c['positions'][0]]),
            damage_monotone=bool(np.all(np.diff(result['damage'])>=0)),minimum_available=float(result['available'].min()),
            partition_residual=float(np.max(abs(result['damage']+result['blocked_stock']+result['available']-1))),
            recovery=[dict(start_day=float(c['days'][i]),end_day=float(c['days'][i+1]),observed_ah=float(c['capacity'][i+1]-c['capacity'][i]),predicted_ah=float(second[i+1]-second[i])) for i in recovery_intervals(c)],
            pairs=[dict(row,predicted_first_ah=float(first[i]),predicted_second_ah=float(second[i]),
                predicted_difference_ah=float(second[i]-first[i]),observed_difference_ah=float(c['capacity'][i]-c['first_capacity'][i])) for i,row in enumerate(c['repeat_rows'])])
        report['stock_bound_passed']=report['implied_initial_capacity_ah']<=3.250001
        reports.append(report)
        curves.extend([curve(c,result,'paired-fit'),curve(c,previous,'previous-protected')])
        states[cell]=dict(days=c['edges'].tolist(),damage=result['damage'].tolist(),blocked_stock=result['blocked_stock'].tolist(),available=result['available'].tolist())
        print('result',json.dumps({k:v for k,v in report.items() if k!='pairs'}),flush=True)
    save(output/'report.json',dict(cases=reports,frozen_sha256=digest(output/'frozen-candidate.json')))
    save(output/'states.json',states)
    status.update(status='complete; paired-discharge research fit; see transfer checks',cases=curves,stage='Pairs and rest constraints; no native promotion')
    save(output/'status.json',status)
    plot_curves(curves,output/'comparison.png')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for ax,row in zip(axes.flat,reports):
        pairs=row['pairs'];days=[r['second_day'] for r in pairs]
        ax.plot(days,[r['observed_difference_ah'] for r in pairs],'o',label='Measured second - first')
        ax.plot(days,[r['predicted_difference_ah'] for r in pairs],label='Predicted second - first')
        ax.set(title=row['id'],xlabel='Physical days',ylabel='Capacity difference, Ah');ax.grid(alpha=.25);ax.legend()
    fig.tight_layout();fig.savefig(output/'repeat-comparison.png',dpi=150);plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    parser.add_argument('--inputs',type=Path,default=Path('data/development/ncr-repeat-access-inputs-20261120-r1'))
    parser.add_argument('--reuse-prefix-run',type=Path)
    parser.add_argument('--diagnostic-weight',type=float)
    parser.add_argument('--weights',type=float,nargs='+')
    args=parser.parse_args();run(args.output,args.inputs,args.reuse_prefix_run,args.diagnostic_weight,args.weights)
