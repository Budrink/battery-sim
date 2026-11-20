"""Refine original held/linear source intervals without changing parameters."""
import argparse
import json
from pathlib import Path
import numpy as np
from . import warm_shell_feedback as warm
from . import turnigy_thermal as pouch
from . import ncr_fresh_response as ncr
from . import shell_response
from .splits import Policy
from .sources import save,digest


def refined(row,factor):
    a=row['trace'];n=len(a['time']);fractions=np.arange(1,factor+1)/factor
    def interpolate(v):return np.r_[v[0],(v[:-1,None]+np.diff(v)[:,None]*fractions).reshape(-1)]
    trace={k:interpolate(v) if isinstance(v,np.ndarray) and v.shape==(n,) else v for k,v in a.items()}
    if a.get('current_interpolation','right_hold')=='right_hold':
        trace['current']=np.r_[a['current'][0],np.repeat(a['current'][1:],factor)]
    else:
        trace['ah']=a['ah'][0]+np.r_[0.,np.cumsum(np.diff(trace['time'])*(trace['current'][1:]+trace['current'][:-1])/2)/3600]
    result={k:v for k,v in row.items() if not k.startswith('_') and k not in ('heat','soc')}
    result['trace']=trace
    return result


def check(case,runner,output):
    results={};previous=None;report=[]
    for factor in (1,2,4):
        row=refined(case,factor);out=runner(row);at_source=out['shell_k'][::factor]
        item=dict(factor=factor,source_clock='Original timestamps retained as every factor-th sample',
            thermal_max_residual_j=float(max(abs(out['residual_j']))),thermal_total_residual_j=float(sum(out['residual_j'])))
        if previous is not None:item['shell_max_change_from_previous_k']=float(max(abs(at_source-previous)))
        if results:item['shell_max_change_from_original_k']=float(max(abs(at_source-results[1])))
        results[factor]=at_source;previous=at_source;report.append(item)
    save(output,report);print(output.name,report[-1],flush=True)


def run(output):
    output.mkdir(parents=True,exist_ok=False);(output/'source.py').write_bytes(Path(__file__).read_bytes())
    inputs={}
    for name,run,suffix in [('samsung','model-samsung-warm-shell-20261120-r4','US06'),('hg2','model-hg2-warm-shell-20261120-r2','HPPC')]:
        folder=Path('data/calibration')/run;frozen=json.loads((folder/'frozen-candidate.json').read_text());plan=json.loads((folder/'plan.json').read_text())
        profile=json.loads(Path(plan['retained_profile']).read_text());profile=profile.get('parameters',profile)
        group=profile['temperature_groups']['25degC'];source=next(Path(r['source']) for r in plan['training'] if '25degC' in r['source'] and suffix in r['source'])
        row=warm.source_row(source,profile,group,frozen['geometry']);row['trace']['current_interpolation']='right_hold'
        inputs[name]={str(folder/'frozen-candidate.json'):digest(folder/'frozen-candidate.json'),str(source):digest(source)}
        check(row,lambda r:warm.simulate(np.array(frozen['thermal_parameters']),r,frozen['electrical'])[0],output/(name+'.json'))
    folder=Path('data/calibration/model-turnigy-warm-shell-20261120-r3');frozen=json.loads((folder/'frozen-candidate.json').read_text());plan=json.loads((folder/'plan.json').read_text())
    profile=json.loads(Path(plan['retained_electrical']).read_text());profile=profile.get('parameters',profile)
    policy=Policy(Path(profile['split_policy']['path']),Path(profile['source']),profile['model_id']);group=profile['temperature_groups']['25 degC']
    path=next(Path(r['source']) for r in plan['source_rows'] if '25 degC' in r['source'] and 'Dis_2C' in r['source'])
    row=pouch.source(path,policy,group);model=frozen['electrical'];b=row['initial_boundary'];temp=row['trace']['temperature_c'][0]+273.15
    rr=model['r1_reference_ohm']*np.exp(-model['r1_alpha_per_k']*(temp-model['reference_temperature_k']))
    row['trace']['initial_rc_v']=rr*b['current_a']*(-np.expm1(-b['elapsed_cc_s']/(rr*model['capacitance_f'])))
    check(row,lambda r:pouch.simulate(np.array(frozen['parameters']),r,model),output/'turnigy.json')
    inputs['turnigy']={str(folder/'frozen-candidate.json'):digest(folder/'frozen-candidate.json'),str(path):digest(path)}
    folder=Path('data/calibration/model-ncr-fresh-shell-20261120-r1');frozen=json.loads((folder/'frozen-candidate.json').read_text());model=json.loads((folder/'electrical-candidate.json').read_text())
    source=ncr.Source(Path('data/experiments/panasonic-ncr18650b-vvirtual-v1'),Path('data/model-registry/splits/panasonic-ncr18650b-vvirtual-v1-v1.json'));row=ncr.source_row(source,'2_009')
    def evaluate(r):
        shell_response.prepare([r],model);return shell_response.simulate(np.array(frozen['parameters']),r)[0]
    check(row,evaluate,output/'ncr.json');inputs['ncr']={str(folder/'frozen-candidate.json'):digest(folder/'frozen-candidate.json'),str(folder/'electrical-candidate.json'):digest(folder/'electrical-candidate.json')}
    save(output/'inputs.json',inputs)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);run(p.parse_args().output)
