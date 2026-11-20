"""Frozen-parameter ablation of protection by reversible stock blocking."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from .protected_access import simulate
from .reversible_aging_pair import simulate as previous_simulate,recovery_intervals
from .sources import save,digest
from .state_aging_pair import CELLS,load_case


def run(output,seed_run):
    output.mkdir(parents=True,exist_ok=False)
    seed=seed_run/'frozen-candidates.json'
    parameters=json.loads(seed.read_text())['families']['reversible']['parameters']
    plan=dict(kind='frozen-parameter mechanism ablation',seed=str(seed),seed_sha256=digest(seed),
        parameters=parameters,additional_parameters=0,refitted=False,native_installed=False,
        law='A=1-D-B; Ddot=(a/(D+d0)+b*D^2)*positive_rate*A; Bdot=kappa*D*absolute_rate*A-B/tau',
        observation='C/C0=A/A_at_initial_reference; X=B/(1-D)',
        role='Previously exposed development cells only; no independent validation claim',
        limits=['Measured voltage/current are conditional inputs; not a closed lifetime solver.',
                'B is protected absolute stock, not a second irreversible damage state.',
                'Recovery restores access, never charge or energy. No native/FSRI changes.',
                'Frozen ablation isolates mechanism; coefficients fitted to old law are not a calibration of new law.'])
    save(output/'plan.json',plan)
    for name in ('protected_access.py','protected_access_screen.py','reversible_aging_pair.py',
                 'reversible_access.py','state_aging_pair.py'):
        shutil.copyfile(Path(__file__).with_name(name),output/name)
    curves=[];reports=[];states={};manifest=[]
    for _,cell,_ in CELLS:
        c=load_case(seed_run,cell)
        if digest(Path(c['raw']))!=c['raw_sha256']:
            raise ValueError('Raw source changed')
        manifest.append(dict(id=cell,raw=c['raw'],raw_sha256=c['raw_sha256'],
            inputs=str(seed_run/(cell+'-input.npz')),inputs_sha256=digest(seed_run/(cell+'-input.npz')),
            metadata_sha256=digest(seed_run/(cell+'-input.json'))))
        for family,operator in [('previous',previous_simulate),('protected',simulate)]:
            result=operator(parameters,c)
            predicted=c['capacity'][0]*result['prediction']
            fine=operator(parameters,c,subdivisions=4)['prediction']*c['capacity'][0]
            error=(predicted-c['capacity'])/c['capacity'][0]
            rows=recovery_intervals(c)
            report=dict(id=cell,family=family,split=c['split'],
                rmse_pp=float(np.sqrt(np.mean(error**2))*100),
                final_predicted_ah=float(predicted[-1]),final_measured_ah=float(c['capacity'][-1]),
                final_damage=float(result['damage'][-1]),
                final_blocked_stock=float(result['healthy'][-1]*result['blocked'][-1]),
                damage_monotone=bool(np.all(np.diff(result['damage'])>=-1e-12)),
                minimum_available=float(result['available'].min()),
                partition_residual=float(np.max(abs(result['damage']+result['healthy']*result['blocked']+result['available']-1))),
                refinement_max_ah=float(np.max(abs(predicted-fine))),
                implied_initial_capacity_ah=float(c['capacity'][0]/result['available'][c['positions'][0]]),
                recovery=[dict(start_day=float(c['days'][i]),end_day=float(c['days'][i+1]),
                    observed_ah=float(c['capacity'][i+1]-c['capacity'][i]),
                    predicted_ah=float(predicted[i+1]-predicted[i])) for i in rows])
            report['stock_bound_passed']=report['implied_initial_capacity_ah']<=3.250001
            reports.append(report)
            curves.append(dict(id=cell+'/'+c['protocol']+'/'+family,split=c['split'],
                days=c['days'].tolist(),measured_capacity_ah=c['capacity'].tolist(),
                predicted_capacity_ah=predicted.tolist(),rmse_fraction=report['rmse_pp']/100))
            states[cell+'/'+family]=dict(days=c['edges'].tolist(),damage=result['damage'].tolist(),
                blocked=result['blocked'].tolist(),available=result['available'].tolist())
            print(json.dumps(report),flush=True)
    save(output/'input-manifest.json',manifest)
    save(output/'report.json',dict(plan=plan,cases=reports))
    save(output/'states.json',states)
    save(output/'status.json',dict(kind='calendar_capacity',model='panasonic-ncr18650b',
        run=output.name,status='Frozen protection ablation complete; not fitted',
        stage='Reversible stock competes with irreversible loss; unchanged coefficients',
        holdout='No coefficients fitted; previously exposed 117/079/118/081 only',cases=curves))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for ax,(_,cell,_) in zip(axes.flat,CELLS):
        rows=[c for c in curves if c['id'].startswith(cell+'/')]
        ax.plot(rows[0]['days'],rows[0]['measured_capacity_ah'],'o',ms=3,label='Measured')
        for c in rows:ax.plot(c['days'],c['predicted_capacity_ah'],label=c['id'].split('/')[-1])
        ax.set(title=rows[0]['id'].rsplit('/',1)[0],xlabel='Physical days',ylabel='Capacity, Ah')
        ax.grid(alpha=.25);ax.legend()
    fig.tight_layout();fig.savefig(output/'comparison.png',dpi=150);plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--seed-run',type=Path,default=Path('data/calibration/model-ncr-reversible-rate-20261120-r6'))
    args=parser.parse_args();run(args.output,args.seed_run)
