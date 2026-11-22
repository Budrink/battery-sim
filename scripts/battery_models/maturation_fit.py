"""Fit labile damage/recombination/maturation without opening final cells."""
import argparse
import json
import math
from pathlib import Path
import shutil

import numpy as np

from .maturation import Simulator,BOUNDS,coefficients
from .protected_access_fast import Simulator as PreviousSimulator
from .protected_access_fit import curve,plot_curves
from .repeat_access_data import load,contrast_residual,first_prediction
from .repeat_access_fit import scores
from .reversible_aging_pair import fit,recovery_intervals
from .sources import save,digest
from .state_aging_pair import CELLS

PREVIOUS=Path('data/calibration/model-ncr-repeat-access-20261120-r2')


def run(output,inputs,weights,seed_run=None,recovery_power=0.,warm_only=False,load_per_surviving=False):
    output.mkdir(parents=True,exist_ok=False)
    old=json.loads((PREVIOUS/'frozen-candidate.json').read_text())
    # Retain the calibrated generation coefficients. Old kappa is NOT a
    # fixation coefficient; only recovery timescale supplies an initial scale.
    seeds=[[*old['parameters'][:4],logit,old['parameters'][5]] for logit in (0.,math.log(9.))]
    if seed_run:
        checkpoint=seed_run/'frozen-candidate.json'
        if checkpoint.exists():seed=json.loads(checkpoint.read_text())['parameters']
        else:seed=min((r for r in json.loads((seed_run/'attempts.json').read_text()) if 'optimizer' in r),key=lambda r:r['optimizer']['cost'])['parameters']
        if warm_only:
            seeds=[seed]
            selected=seed_run/'selection.json'
            if selected.exists():
                sel=json.loads(selected.read_text());seeds.append(next(r['parameters'] for r in sel['families'] if r['weight']==sel['selected_weight']))
        else:seeds.insert(0,seed)
    plan=dict(fit_cells=['2_117','2_079'],development_cells=['2_118','2_081'],final_opened=False,
        input_cache=str(inputs),input_manifest_sha256=digest(inputs/'manifest.json'),
        seed=str(PREVIOUS/'frozen-candidate.json'),seed_sha256=digest(PREVIOUS/'frozen-candidate.json'),
        seed_run=str(seed_run) if seed_run else None,initial_parameters=seeds,
        law='D=P+L; A=1-D; G=(a/(D+d0)+b*D^2)*positive_rate*A; Pdot=f*L/tau; recovery=(1-f)*(1-P)^n*L/tau; Ldot=G-f*L/tau-recovery',
        parameter_names=['log_a','log_b','log_d0','beta_per_V','logit_fixed_fraction','log_tau_days'],bounds=BOUNDS,
        observation='C/C0=A(endpoint)/A(first reference). Conditional capacity proxy; not closed voltage-cutoff or microscopic chemistry.',
        state_start='P=L=0 at first logged raw sample; include complete logged prehistory before C0.',
        roles='Previously exposed research/development cells; final cells sealed.',
        selection='First75% fit; last25% training pairs select repeat weight by equal capacity+repeat MSE. Then full fit same training cells.',
        weights=weights,recovery_power=recovery_power,load_per_surviving=load_per_surviving,native_installed=False,thermal_law_changed=False,
        energy='Accessibility only; no return of spent chemical stock, SOC or heat.',
        seed_mapping='a,b,d0,beta and tau inherited from paired protected law; new fixation fraction starts .5/.9. All states/scores recomputed.')
    if load_per_surviving:plan['law']=plan['law'].replace('positive_rate*A','positive_rate*A/(1-P)')
    save(output/'plan.json',plan)
    for name in ('maturation_fit.py','maturation.py','maturation_kernel.cpp','reversible_aging_pair.py','repeat_access_data.py'):
        shutil.copyfile(Path(__file__).with_name(name),output/name)
    sim=Simulator(output/'kernel',recovery_power,load_per_surviving);previous=PreviousSimulator(output/'previous-kernel')
    train=[load(inputs,c) for c in plan['fit_cells']]
    for c in train:
        if digest(Path(c['raw']))!=c['raw_sha256']:raise ValueError('Raw changed')
    status=dict(kind='calendar_capacity',model='panasonic-ncr18650b',run=output.name,status='running',
        stage='Partially reversible damage: generation, recombination and fixation',holdout=plan['roles'],
        cases=[curve(c,previous(old['parameters'],c),'previous-paired') for c in train])
    save(output/'status.json',status)
    live=Path('data/calibration/model-electrical-live/status.json');temp=live.with_suffix('.new')
    temp.unlink(missing_ok=True);temp.symlink_to((output/'status.json').resolve());temp.replace(live)
    attempts=[];families=[]
    def estimate(seed,prefix,weight,number):
        callback=lambda c,r,stop:contrast_residual(c,r,stop,weight)
        def progress(calls,error):
            status['stage']=f'Maturation {"prefix" if prefix else "full"}, weight{weight:g}, seed{number}, calls{calls}, objective{error:.5g}'
            save(output/'status.json',status);print(status['stage'],flush=True)
        try:
            p,info=fit(train,seed,True,prefix,progress,simulator=sim,parameter_bounds=BOUNDS,
                       max_nfev=500,extra_residual=callback)
        except ValueError as error:
            row=dict(prefix=prefix,weight=weight,seed=number,error=str(error))
            attempts.append(row);save(output/'attempts.json',attempts)
            print('fit_failed',json.dumps(row),flush=True)
            return None
        row=dict(prefix=prefix,weight=weight,seed=number,parameters=p.tolist(),optimizer=info)
        attempts.append(row);save(output/'attempts.json',attempts)
        status['cases']=[curve(c,sim(p,c),'maturation-current') for c in train];save(output/'status.json',status)
        print('fit_complete',json.dumps(row),flush=True)
        return row
    for w in weights:
        choices=[estimate(s,True,w,i) for i,s in enumerate(seeds)]
        best=min((r for r in choices if r is not None),key=lambda r:r['optimizer']['cost'])
        forecast=[scores(c,sim(best['parameters'],c),int(.75*len(c['days']))) for c in train]
        avg={k:float(np.sqrt(np.mean([r[k]**2 for r in forecast]))) for k in forecast[0]}
        families.append(dict(weight=w,parameters=best['parameters'],forecast=avg))
        save(output/'selection-progress.json',families);print('forecast',json.dumps(families[-1]),flush=True)
    winner=min(families,key=lambda r:r['forecast']['joint_rmse_pp']);weight=winner['weight']
    save(output/'selection.json',dict(selected_weight=weight,families=families,uses_other_cell_targets=False))
    full=[estimate(s,False,weight,i) for i,s in enumerate([winner['parameters'],seeds[0]])]
    del train
    finalize(output)


def finalize(output):
    """Freeze only converged training fits, then recompute all exposed checks."""
    plan=json.loads((output/'plan.json').read_text());inputs=Path(plan['input_cache'])
    full=[r for r in json.loads((output/'attempts.json').read_text()) if not r['prefix'] and 'optimizer' in r]
    weight=json.loads((output/'selection.json').read_text())['selected_weight']
    full=[r for r in full if r['weight']==weight]
    sim=Simulator(output/'finalization-kernel',plan.get('recovery_power',0.),plan.get('load_per_surviving',False))
    previous=PreviousSimulator(output/'finalization-previous-kernel')
    old=json.loads((PREVIOUS/'frozen-candidate.json').read_text())
    status=json.loads((output/'status.json').read_text())
    best=min(full,key=lambda r:r['optimizer']['cost']);p=best['parameters']
    save(output/'frozen-candidate.json',dict(parameters=p,coefficients=coefficients(p),selected_weight=weight,
         plan=plan,optimizer=best['optimizer'],qualification='research candidate; transfer not assumed'))
    reports=[];curves=[];states={}
    for _,cell,_ in CELLS:
        c=load(inputs,cell)
        if digest(Path(c['raw']))!=c['raw_sha256']:raise ValueError('Raw changed')
        r=sim(p,c);before=previous(old['parameters'],c);capacity=r['prediction']*c['capacity'][0]
        first=first_prediction(c,r)*c['capacity'][0]
        row=dict(id=cell,split=c['split'],new=scores(c,r),previous=scores(c,before),
            final_predicted_ah=float(capacity[-1]),final_measured_ah=float(c['capacity'][-1]),
            persistent_final=float(r['persistent'][-1]),labile_final=float(r['labile'][-1]),
            persistent_monotone=bool(np.all(np.diff(r['persistent'])>=0)),
            minimum_available=float(r['available'].min()),
            partition_residual=float(np.max(abs(r['persistent']+r['labile']+r['available']-1))),
            implied_initial_capacity_ah=float(c['capacity'][0]/r['available'][c['positions'][0]]),
            recovery=[dict(start_day=float(c['days'][i]),end_day=float(c['days'][i+1]),observed_ah=float(c['capacity'][i+1]-c['capacity'][i]),predicted_ah=float(capacity[i+1]-capacity[i])) for i in recovery_intervals(c)],
            pairs=[dict(v,predicted_first_ah=float(first[i]),predicted_second_ah=float(capacity[i])) for i,v in enumerate(c['repeat_rows'])])
        row['stock_bound_passed']=row['implied_initial_capacity_ah']<=3.250001
        reports.append(row);curves.extend([curve(c,r,'maturation'),curve(c,before,'previous-paired')])
        states[cell]={k:r[k].tolist() for k in ('persistent','labile','damage','available')}
        states[cell]['days']=c['edges'].tolist()
        print('result',json.dumps({k:v for k,v in row.items() if k!='pairs'}),flush=True)
    save(output/'report.json',dict(cases=reports,frozen_sha256=digest(output/'frozen-candidate.json')))
    save(output/'states.json',states);plot_curves(curves,output/'comparison.png')
    status.update(status='complete; research candidate; inspect transfer',stage='Maturation fit and exposed-cell checks complete; no native promotion',cases=curves)
    save(output/'status.json',status)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    parser.add_argument('--inputs',type=Path,default=Path('data/development/ncr-repeat-access-inputs-20261120-r1'))
    parser.add_argument('--weights',type=float,nargs='+',default=[0.,1.]);parser.add_argument('--seed-run',type=Path)
    parser.add_argument('--recovery-power',type=float,default=0.);parser.add_argument('--warm-only',action='store_true')
    parser.add_argument('--load-per-surviving',action='store_true')
    args=parser.parse_args();run(args.output,args.inputs,args.weights,args.seed_run,args.recovery_power,args.warm_only,args.load_per_surviving)
