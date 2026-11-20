"""Extend retained HG2 analytic response across cold and warm cycling cases."""
import argparse
import json
from pathlib import Path
import numpy as np
from .model import load_cases
from .analytic_aging import fit,predict,scores,curves
from .calibrate import atomic_json
from .stage_io import begin,publish,state


def run(series,seed_path,output,monitor=None,cold_only=False):
    begin(output,__file__,series,monitor);_,catalog=load_cases(series)
    cases=[c for c in catalog if c['configuration']['age_type']=='2'];train=[c for c in cases if c['split']=='fit']
    seed=json.loads(seed_path.read_text());warm=[c for c in cases if float(c['configuration']['age_temp'])>=25]
    cold=[c for c in cases if float(c['configuration']['age_temp'])<25]
    if cold_only:train=[c for c in cold if c['split']=='fit']
    baseline=dict(warm=scores(seed,warm),cold=scores(seed,cold))
    atomic_json(output/'baseline-report.json',baseline)
    st=state(output,'3/4 Cold-cycle extension','Retained analytic log/power law; same physical time/throughput; evaluate 0/10 C and preserve 25/40 C evidence')
    st.update(cases=curves(seed,cases),assessment='Frozen warm law evaluated before any cold fitting')
    publish(output,st,monitor)
    masks={c['id']:(np.arange(len(c['days']))%3!=2)&(c['days']>0) for c in train}
    checks={c['id']:np.arange(len(c['days']))%3==2 for c in train}
    history=[];best=None
    for scale in (1.,.5,2.):
        initial=np.array(seed['parameters']);initial[-1]=np.clip(initial[-1]+np.log(scale),np.log(5),np.log(1500))
        for penalty in (.001,.005,.02):
            model=fit(train,'log_power',True,penalty,initial,masks)
            score=scores(model,train,checks)['aggregate']['fit']
            history.append(dict(tau_seed_scale=scale,penalty=penalty,missing_point_rmse_fraction=score,converged=model['optimizer_success']))
            atomic_json(output/f'candidate-{len(history)}.json',model)
            if best is None or score<best[0]:
                best=(score,model);st.update(cases=curves(model,train),evaluations=len(history),assessment=str(history[-1]));publish(output,st,monitor)
            print(json.dumps(history[-1]),flush=True)
    chosen=best[1];model=fit(train,'log_power',True,chosen['penalty'],chosen['parameters'])
    report=dict(all=scores(model,cases),warm=scores(model,warm),cold=scores(model,cold),selection=history,calibration_complete=False)
    model.update(status='cold/warm empirical candidate, not native promotion',source_seed=str(seed_path),
        scope='KIT constant cycling at 0/10/25/40 C; nominal bath boundary; no plating or R1 mechanism identified',
        equation=seed['equation'],coefficient_equations=seed['coefficient_equations'],stress_definition=seed['stress_definition'],
        parameter_layout=seed['parameter_layout'],fresh_cycle_loss_upper_bound=seed['fresh_cycle_loss_upper_bound'])
    if cold_only:
        model['scope']='KIT constant cycling 0/10 C only; warm extrapolation is diagnostic and must not replace retained warm candidate'
        report['warm_scope']='Out-of-domain extrapolation diagnostic, not a replacement for retained warm law'
    atomic_json(output/'frozen-candidate.json',model);atomic_json(output/'report.json',report)
    st.update(status='stage complete',cases=curves(model,cold if cold_only else cases),parameters=model,
              assessment=f"Cold {report['cold']['aggregate']}; warm {'out-of-domain diagnostic only' if cold_only else report['warm']['aggregate']}")
    publish(output,st,monitor);print(json.dumps({k:report[k]['aggregate'] for k in ('all','cold','warm')}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('series','seed','output'):p.add_argument(name,type=Path)
    p.add_argument('--monitor',type=Path);p.add_argument('--cold-only',action='store_true')
    a=p.parse_args();run(a.series,a.seed,a.output,a.monitor,a.cold_only)
