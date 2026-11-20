"""Frozen complete 1C E66 discharge checks, with a disclosed CC prehistory.

Only the first source Ah counter initializes charge already removed before the
first logged row. Subsequent SOC is current-integrated, never counter-reset.
The initial RC estimate assumes that short unlogged interval had the declared
constant discharge current and began from rest. No voltage fitting occurs.
"""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from .characterization import load
from .frozen_aging_validation import content_hash
from .frozen_turnigy_validation import verify
from .polarization import variable_resistance
from .sources import digest,save

MODEL='lg-e66'


def prepare(profile_path,destination,output,groups=('10degC','25degC')):
    wrapper=json.loads(profile_path.read_text());p=wrapper['parameters']
    if wrapper['model_id']!=MODEL:raise ValueError('E66 profile required')
    root=Path('data/experiments/lg-e66-mcmaster-v1');policy_path=Path(p['split_policy']['path'])
    policy=json.loads(policy_path.read_text());files=[]
    if policy['model_id']!=MODEL:raise ValueError('Wrong source split')
    for group in groups:
        selected=[r for r in policy['files'] if '/'+group+'/' in r['path'] and r['path'].endswith('_Dis_1C.mat')]
        if len(selected)!=1 or selected[0]['role']!='final_validation':raise ValueError('One sealed1C test per group required')
        if p['temperature_groups'][group].get('current_interpolation')!='right_hold':raise ValueError('Audited source convention required')
        files.append(dict(selected[0],temperature_group=group))
    for path in destination.glob('*.access.json'):
        used=json.loads(path.read_text()).get('files',[])
        if {r['path'] for r in files}.intersection(x for x in used if isinstance(x,str)):raise ValueError('Final protocol already exposed')
    for row in files:
        if digest(root/row['path'])!=row['sha256']:raise ValueError('Source changed')
    readme=root/'raw/0-Readme - Cell.txt'
    modules=('frozen_e66_validation.py','characterization.py','polarization.py','sources.py',
             'frozen_aging_validation.py','frozen_turnigy_validation.py','turnigy.py')
    plan=dict(model_id=MODEL,profile_path=str(profile_path),profile_sha256=digest(profile_path),
        policy_path=str(policy_path),policy_sha256=digest(policy_path),source=str(root),files=files,
        readme=str(readme),readme_sha256=digest(readme),output=str(output),
        code={str(Path(__file__).with_name(n)):digest(Path(__file__).with_name(n)) for n in modules},
        scope='Whole1C discharges at '+', '.join(groups)+'; single donor E66 in its module, same-source-cell protocol validation only',
        initialization='Full charge before declaredCC; first logged Ah gives unobserved charge. InitialVp from constant firstI over q0/I duration, starting at restedVp0. No later counter feedback.',
        acceptance=dict(time_rmse_v_max=.05,row_rmse_v_max=.075,max_abs_v_max=.25,
            counter_error_ah_max=.05,rc_residual_j_max=1e-6,max_input_gap_s=5.,
            min_discharge_ah=40.,initial_ah_min=-.1,initial_ah_max=0.,initial_elapsed_s_max=10.,
            cc_current_a_min=-67.,cc_current_a_max=-63.,soc_min=-.03,soc_max=1.03),
        limits=['Original source capacity/OCV/R retained;25C uses the publisher C20 correction measured after characterization.',
                'No thermal/module/aging/native qualification or extrapolation beyond tested groups; no prefix substituted for failed full input.',
                'Prehistory is a stated constant-current initialization approximation, not reconstructed measurements.'],
        after_opening='No refit; later fitting spends independence',created_at=datetime.now(timezone.utc).isoformat())
    destination.mkdir(parents=True,exist_ok=True);path=destination/(content_hash(plan)+'.json')
    with path.open('x') as stream:json.dump(plan,stream,indent=2);stream.write('\n')
    return path


def simulate(model,trace):
    t=trace['time'];i=trace['current'];dt=np.diff(t);q0=float(trace['ah'][0])
    if len(t)<2 or t[-1]<=t[0]:raise ValueError('Forward source duration required')
    if i[0]>=0 or q0>0:raise ValueError('Discharge prehistory requires negative current and nonpositive initialAh')
    elapsed=q0*3600/i[0]
    charge=q0+np.r_[0.,np.cumsum(dt*i[1:]/3600)]
    soc=1+charge/model['c20_discharge_capacity_ah']
    branches=model.get('rc_branches')
    if branches is None:
        branches=[dict(resistance_ohm=model['r1_ohm'],tau_s=model['tau_s'],capacitance_f=model['polarization_capacitance_f'])]
    rc=None
    for branch in branches:
        r=branch['resistance_ohm'];tau=branch['tau_s'];c=branch['capacitance_f']
        if not np.isclose(r*c,tau,rtol=1e-12):raise ValueError('Inconsistent RC parameters')
        vp0=r*i[0]*-np.expm1(-elapsed/tau)
        account=variable_resistance(t,i,np.full(len(dt),r),c,vp0,'right_hold')
        keys=('voltage_v','branch_work_j','resistor_heat_j','capacitor_energy_j','residual_j')
        if rc is None:rc={k:account[k].copy() for k in keys}
        else:
            for k in rc:rc[k]+=account[k]
    v=np.interp(soc,model['soc'],model['ocv_v'])+i*np.interp(soc,model['soc'],model['r0_ohm'])+rc['voltage_v'];e=v-trace['voltage']
    metrics=dict(row_rmse_v=float(np.sqrt(np.mean(e**2))),time_rmse_v=float(np.sqrt(np.trapz(e**2,t)/(t[-1]-t[0]))),
        max_abs_v=float(abs(e).max()),counter_error_ah=float(abs(charge-trace['ah']).max()),
        rc_residual_j=float(abs(rc['residual_j']).max()),max_input_gap_s=float(dt.max()),
        discharge_ah=float(-(charge[-1]-charge[0])),initial_ah=q0,initial_elapsed_s=float(elapsed),
        current_min_a=float(i.min()),current_max_a=float(i.max()),soc_min=float(soc.min()),soc_max=float(soc.max()),
        duration_s=float(t[-1]-t[0]),rows=len(t),source_temperature_range_c=[float(trace['temperature_c'].min()),float(trace['temperature_c'].max())])
    return metrics,v,soc,rc


def execute(path):
    plan=verify(path);out=Path(plan['output']);out.mkdir(parents=True,exist_ok=False);save(out/'plan.json',plan)
    frozen=out/'frozen-profile.json';frozen.write_bytes(Path(plan['profile_path']).read_bytes())
    if digest(frozen)!=plan['profile_sha256']:raise ValueError('Profile changed before decode')
    archive=out/'frozen-source';archive.mkdir()
    for name,expected in plan['code'].items():
        target=archive/Path(name).name;target.write_bytes(Path(name).read_bytes())
        if digest(target)!=expected:raise ValueError('Code changed before decode')
    receipt=dict(plan=str(path),files=[r['path'] for r in plan['files']],opened_at=datetime.now(timezone.utc).isoformat(),
                 meaning='Targets exposed including decode failures; no later refit may reuse independence')
    with path.with_suffix('.access.json').open('x') as stream:json.dump(receipt,stream,indent=2);stream.write('\n')
    save(out/'observation-access.json',receipt);p=json.loads(frozen.read_text())['parameters'];cases={};curves=[];lim=plan['acceptance']
    for row in plan['files']:
        name=row['path'];source=Path(plan['source'])/name
        try:
            trace=load(source);raw=loadmat(source,simplify_cells=True)['meas']
            status=np.asarray(raw['Status']).reshape(-1)
            metrics,v,soc,rc=simulate(p['temperature_groups'][row['temperature_group']],trace)
            gates={k:metrics[k]<=lim[k+'_max'] for k in ('row_rmse_v','time_rmse_v','max_abs_v','counter_error_ah','rc_residual_j')}
            gates.update(full_discharge_status=bool(np.all(status=='DCH')),input_clock=metrics['max_input_gap_s']<=lim['max_input_gap_s'],
                cc_current=metrics['current_min_a']>=lim['cc_current_a_min'] and metrics['current_max_a']<=lim['cc_current_a_max'],
                initialization=lim['initial_ah_min']<=metrics['initial_ah']<=lim['initial_ah_max'] and metrics['initial_elapsed_s']<=lim['initial_elapsed_s_max'],
                excitation=metrics['discharge_ah']>=lim['min_discharge_ah'],soc_domain=metrics['soc_min']>=lim['soc_min'] and metrics['soc_max']<=lim['soc_max'])
            metrics.update(accepted=all(gates.values()),gates=gates)
            np.savez_compressed(out/(source.stem+'.npz'),time_s=trace['time'],current_a=trace['current'],soc=soc,
                measured_voltage_v=trace['voltage'],predicted_voltage_v=v,rc_work_j=rc['branch_work_j'],rc_heat_j=rc['resistor_heat_j'],rc_energy_j=rc['capacitor_energy_j'])
            ids=np.unique(np.linspace(0,len(soc)-1,min(len(soc),1800)).astype(int))
            curves.append(dict(id=name,split='Frozen whole1C final protocol',time_s=trace['time'][ids].tolist(),
                measured_voltage_v=trace['voltage'][ids].tolist(),predicted_voltage_v=v[ids].tolist(),voltage_rmse_v=metrics['row_rmse_v']))
        except (ValueError,KeyError) as error:metrics=dict(accepted=False,error=str(error),scope='Whole source failed; no prefix substituted')
        cases[name]=metrics;print(name,metrics,flush=True);save(out/'report.json',dict(cases=cases,complete=False))
    unchanged=digest(Path(plan['profile_path']))==plan['profile_sha256']
    result=dict(accepted=unchanged and all(x['accepted'] for x in cases.values()),cases=cases,parameters_unchanged=unchanged,
                plan=str(path),scope=plan['scope'],complete=True,native_installed=False)
    save(out/'report.json',result);save(out/'status.json',dict(kind='electrical',model=MODEL,run=out.name,cases=curves,
        status='frozen validation passed' if result['accepted'] else 'frozen validation failed',stage=plan['scope'],
        holdout=str(len(plan['files']))+' whole1C files opened under frozen plan; other final protocols unchanged',assessment='Full input; prehistory disclosed; no fit or subsequent SOC reset'))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('prepare')
    for key in ('profile','destination','output'):p.add_argument(key,type=Path)
    p.add_argument('--groups',nargs='+',default=['10degC','25degC'])
    p=sub.add_parser('execute');p.add_argument('plan',type=Path)
    a=parser.parse_args()
    print(prepare(a.profile,a.destination,a.output,a.groups) if a.action=='prepare' else json.dumps(execute(a.plan),indent=2))
