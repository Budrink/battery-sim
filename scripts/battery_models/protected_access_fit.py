"""Fit competing accessible/blocked/destroyed stocks on the existing two cells."""
import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np

from .protected_access_fast import Simulator
from .reversible_aging_pair import fit,recovery_intervals
from .sources import digest,save
from .state_aging_pair import CELLS,load_case


def plot_curves(curves,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for ax,(_,cell,_) in zip(axes.flat,CELLS):
        rows=[c for c in curves if c['id'].startswith(cell+'/')]
        if not rows:continue
        ax.plot(rows[0]['days'],rows[0]['measured_capacity_ah'],'o',ms=3,label='Measured')
        for row in rows:ax.plot(row['days'],row['predicted_capacity_ah'],label=row['id'].rsplit('/',1)[-1])
        ax.set(title=rows[0]['id'].rsplit('/',1)[0],xlabel='Physical days',ylabel='Capacity, Ah')
        ax.grid(alpha=.25);ax.legend()
    fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)


def curve(case,result,family):
    prediction=result['prediction']*case['capacity'][0]
    error=(prediction-case['capacity'])/case['capacity'][0]
    return dict(id=case['id']+'/'+case['protocol']+'/'+family,split=case['split'],
        days=case['days'].tolist(),measured_capacity_ah=case['capacity'].tolist(),
        predicted_capacity_ah=prediction.tolist(),rmse_fraction=float(np.sqrt(np.mean(error**2))))


def run(output,seed_run,kappa_upper=100.,damage_dependent=True,protected_seed=None):
    output.mkdir(parents=True,exist_ok=False)
    seed_file=seed_run/'frozen-candidates.json'
    seed=json.loads(seed_file.read_text())['families']['reversible']['parameters']
    previous_selection=json.loads((seed_run/'selection.json').read_text())
    prefix_seed=next(row for row in previous_selection['families'] if row['family']=='reversible')
    if protected_seed:
        seed=json.loads((protected_seed/'frozen-candidate.json').read_text())['parameters']
        prefix_seed=dict(prefix_seed,parameters=json.loads((protected_seed/'selection.json').read_text())['parameters'])
    if not damage_dependent:
        # Removing the D susceptibility changes the meaning of kappa. Start
        # from the retained irreversible limit, not kappa100 times unity.
        # No chemistry/default reset: all four damage coefficients inherited.
        old=json.loads(seed_file.read_text())['families']['irreversible']['parameters']
        seed=[*old,math.log(.001),seed[5]]
        old_prefix=next(row for row in previous_selection['families'] if row['family']=='irreversible')
        prefix_seed=dict(prefix_seed,parameters=[*old_prefix['parameters'],math.log(.1),seed[5]])
    plan=dict(kind='protected reversible accessibility research fit',seed=str(seed_file),seed_sha256=digest(seed_file),
        input_cache=str(seed_run),fit_cells=['2_117','2_079'],development_cells=['2_118','2_081'],
        parameters_added=0,kappa_upper=kappa_upper,damage_dependent_blocking=damage_dependent,
        protected_seed=str(protected_seed) if protected_seed else None,
        protected_seed_sha256=digest(protected_seed/'frozen-candidate.json') if protected_seed else None,
        roles='Previously exposed cells; no independent final validation',
        law='A=1-D-B; Ddot=(a/(D+d0)+b*D^2)*positive_rate*A; Bdot=kappa*D*absolute_rate*A-B/tau',
        selection='Fit first75% references on117/079; compare forecast last25% with previous law; then full fit same cells. Other-cell targets never guide optimizer or seed selection.',
        input_uncertainty='Finite time/voltage bins require separate input refinement after fitting.',
        native_installed=False,final_cells_opened=False)
    if not damage_dependent:plan['law']=plan['law'].replace('kappa*D*','kappa*')
    save(output/'plan.json',plan)
    for name in ('protected_access_fast.py','protected_access_fit.py','protected_access.py',
                 'reversible_aging_pair.py','state_aging_pair.py'):
        shutil.copyfile(Path(__file__).with_name(name),output/name)
    simulator=Simulator(output/'kernel',damage_dependent=damage_dependent)
    status=dict(kind='calendar_capacity',model='panasonic-ncr18650b',run=output.name,status='running',
        stage='Joint protected-stock fit;117/079 only',holdout=plan['roles'],cases=[])
    save(output/'status.json',status)
    train=[load_case(seed_run,c) for c in plan['fit_cells']]
    for c in train:
        if digest(Path(c['raw']))!=c['raw_sha256']:raise ValueError('Source changed')
    attempts=[]
    for prefix in (True,False):
        candidates=[prefix_seed['parameters'],seed] if prefix else [selected,seed]
        fitted=[]
        for index,start in enumerate(candidates):
            def progress(calls,error):
                print('fit',prefix,index,calls,error,flush=True)
                status.update(stage=f'Protected-stock {"prefix" if prefix else "full"} fit seed{index}; calls{calls}; objective{error:.6g}')
                save(output/'status.json',status)
            parameters,optimizer=fit(train,start,True,prefix,progress,simulator=simulator,kappa_upper=kappa_upper,max_nfev=500)
            row=dict(prefix=prefix,seed=index,parameters=parameters.tolist(),optimizer=optimizer)
            attempts.append(row);fitted.append(row)
            save(output/'attempts.json',attempts)
            print('fit_complete',json.dumps(row),flush=True)
        winner=min(fitted,key=lambda row:row['optimizer']['cost'])
        selected=winner['parameters']
        if prefix:
            errors=[]
            for c in train:
                stop=int(.75*len(c['days']))
                error=simulator(selected,c)['prediction'][stop:]-c['capacity'][stop:]/c['capacity'][0]
                errors.append(float(np.mean(error**2)))
            selection=dict(protected_forecast_rmse_pp=100*math.sqrt(np.mean(errors)),
                previous_forecast_rmse_pp=prefix_seed['forecast_rmse_pp'],parameters=selected,
                criterion='Same two training cells, held-out last25% references; no other-cell targets')
            selection['protected_preferred']=selection['protected_forecast_rmse_pp']<selection['previous_forecast_rmse_pp']
            save(output/'selection.json',selection)
            print('selection',json.dumps(selection),flush=True)
        status['cases']=[curve(c,simulator(selected,c),'protected') for c in train]
        save(output/'status.json',status)
    frozen=dict(parameters=selected,plan=plan,selection=selection,optimizer=winner['optimizer'],
        coefficients=dict(a=math.exp(selected[0]),b=math.exp(selected[1]),d0=math.exp(selected[2]),
                          beta=selected[3],kappa=math.exp(selected[4]),tau_days=math.exp(selected[5])),
        qualification='research candidate; no native promotion')
    save(output/'frozen-candidate.json',frozen)
    curves=[];reports=[];states={};manifest=[]
    baseline=json.loads((seed_run/'status.json').read_text())['cases']
    for _,cell,_ in CELLS:
        c=load_case(seed_run,cell)
        if digest(Path(c['raw']))!=c['raw_sha256']:raise ValueError('Source changed')
        manifest.append(dict(id=cell,raw=c['raw'],raw_sha256=c['raw_sha256'],
            input_sha256=digest(seed_run/(cell+'-input.npz')),metadata_sha256=digest(seed_run/(cell+'-input.json'))))
        result=simulator(selected,c);fine=simulator(selected,c,subdivisions=4)
        row=curve(c,result,'protected');curves.append(row)
        for old in baseline:
            if old['id']==cell+'/'+c['protocol']+'/reversible':
                curves.append(dict(old,id=cell+'/'+c['protocol']+'/previous'))
        prediction=np.array(row['predicted_capacity_ah'])
        report=dict(id=cell,split=c['split'],rmse_pp=100*row['rmse_fraction'],
            final_measured_ah=float(c['capacity'][-1]),final_predicted_ah=float(prediction[-1]),
            final_damage=float(result['damage'][-1]),final_blocked_stock=float(result['blocked_stock'][-1]),
            implied_initial_capacity_ah=float(c['capacity'][0]/result['available'][c['positions'][0]]),
            damage_monotone=bool(np.all(np.diff(result['damage'])>=0)),minimum_available=float(result['available'].min()),
            partition_residual=float(np.max(abs(result['damage']+result['blocked_stock']+result['available']-1))),
            refinement_max_ah=float(np.max(abs(result['prediction']-fine['prediction']))*c['capacity'][0]),
            recovery=[dict(start_day=float(c['days'][i]),end_day=float(c['days'][i+1]),
                observed_ah=float(c['capacity'][i+1]-c['capacity'][i]),predicted_ah=float(prediction[i+1]-prediction[i])) for i in recovery_intervals(c)])
        report['stock_bound_passed']=report['implied_initial_capacity_ah']<=3.250001
        reports.append(report)
        states[cell]=dict(days=c['edges'].tolist(),damage=result['damage'].tolist(),blocked_stock=result['blocked_stock'].tolist(),available=result['available'].tolist())
        print('result',json.dumps(report),flush=True)
    save(output/'input-manifest.json',manifest)
    save(output/'report.json',dict(cases=reports,frozen_sha256=digest(output/'frozen-candidate.json'),selection=selection))
    save(output/'states.json',states)
    status.update(status='complete; research candidate; see transfer checks',stage='Joint protected-stock fit complete',cases=curves)
    save(output/'status.json',status)
    plot_curves(curves,output/'comparison.png')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--seed-run',type=Path,default=Path('data/calibration/model-ncr-reversible-rate-20261120-r6'))
    parser.add_argument('--protected-seed',type=Path)
    parser.add_argument('--kappa-upper',type=float,default=100.)
    parser.add_argument('--load-only-blocking',action='store_true')
    args=parser.parse_args();run(args.output,args.seed_run,args.kappa_upper,not args.load_only_blocking,args.protected_seed)
