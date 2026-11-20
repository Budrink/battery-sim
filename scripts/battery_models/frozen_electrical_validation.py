"""Predeclared whole-protocol HG2 warm electrical validation, without refitting.

Uses the source's full-charge boundary and integrates input current, including
all source rows. It does not reset SOC at cycler Ah-counter resets or validate
thermal chamber boundaries, aging, cold temperatures, or independent cells.
"""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import numpy as np

from .characterization import load
from .polarization import variable_resistance
from .sources import digest,save
from .frozen_aging_validation import content_hash


def prepare(profile_path,destination,output):
    profile=json.loads(profile_path.read_text())
    if profile['model_id']!='lg-inr18650hg2' or profile['final_validation_opened']:
        raise ValueError('Expected an unopened HG2 electrical candidate')
    params=profile['parameters'];policy_path=Path(params['split_policy']['path'])
    policy=json.loads(policy_path.read_text());source=Path(params['source'])
    files=[r for r in policy['files'] if r['role']=='final_validation' and 'PausCycl' in r['path'] and any('/'+g+'/' in r['path'] for g in ('25degC','40degC'))]
    if len(files)!=2 or any(r['previously_scored'] for r in files):
        raise ValueError('Expected two unopened warm whole protocols')
    for row in files:
        if digest(source/row['path'])!=row['sha256']:raise ValueError('Validation source hash changed')
    readme=source/'raw/Readme file - Description of Experimental Tests.txt'
    code=[Path(__file__),Path(__file__).with_name('characterization.py'),Path(__file__).with_name('polarization.py')]
    plan=dict(format_version=1,model_id=profile['model_id'],profile_path=str(profile_path),profile_sha256=digest(profile_path),
        policy_path=str(policy_path),policy_sha256=digest(policy_path),source=str(source),files=files,
        readme=str(readme),readme_sha256=digest(readme),code={str(p):digest(p) for p in code},output=str(output),
        scope='Warm 25/40 C whole PausCycl electrical protocols on the same source cell; not independent-cell/thermal/aging validation',
        initial_condition='SOC=1 after source-declared 1C charge to 4.2 V / 50 mA cutoff; Vp=R1*0.05 A. No fitted offset, resets, or temperature correction.',
        current_convention='Linear source current; exact signed charge integration; Ah counter used for diagnostics only',
        scoring='All rows without prefix selection; time-weighted and row-weighted voltage errors; no target-based cut',
        acceptance=dict(time_rmse_v_max=.05,row_rmse_v_max=.075,max_abs_v_max=.25,
            soc_min_allowed=-.03,soc_max_allowed=1.03,absolute_throughput_ah_min=.3,rc_residual_j_max=1e-6,
            rationale='First-pass engineering electrical tolerances, not claimed instrument accuracy'),
        after_opening='No refitting against these outcomes; any subsequent fitting spends independence',
        created_at=datetime.now(timezone.utc).isoformat())
    destination.mkdir(parents=True,exist_ok=True);path=destination/(content_hash(plan)+'.json')
    with path.open('x') as stream:json.dump(plan,stream,indent=2);stream.write('\n')
    return path


def verify(path):
    p=json.loads(path.read_text())
    if path.stem!=content_hash(p):raise ValueError('Validation plan changed')
    for key in ('profile','policy'):
        if digest(Path(p[key+'_path']))!=p[key+'_sha256']:raise ValueError('Frozen '+key+' changed')
    if digest(Path(p['readme']))!=p['readme_sha256']:raise ValueError('Boundary documentation changed')
    for name,expected in p['code'].items():
        if digest(Path(name))!=expected:raise ValueError('Frozen validation code changed')
    for row in p['files']:
        if digest(Path(p['source'])/row['path'])!=row['sha256']:raise ValueError('Frozen source changed')
    return p


def execute(path):
    plan=verify(path);output=Path(plan['output']);output.mkdir(parents=True,exist_ok=False)
    save(output/'plan.json',plan)
    receipt=dict(plan=str(path),plan_sha256=digest(path),profile_sha256=plan['profile_sha256'],
        files=[r['path'] for r in plan['files']],opened_at=datetime.now(timezone.utc).isoformat(),
        interpretation='Access begins now, including any subsequently failed decoder; targets become exposed')
    with path.with_suffix('.access.json').open('x') as stream:json.dump(receipt,stream,indent=2);stream.write('\n')
    save(output/'observation-access.json',receipt)
    profile=json.loads(Path(plan['profile_path']).read_text())['parameters'];reports={};curves=[]
    for row in plan['files']:
        name=row['path'];group=Path(name).parts[1];model=profile['temperature_groups'][group]
        try:
            trace=load(Path(plan['source'])/name)
            t=trace['time'];i=trace['current'];dt=np.diff(t)
            if t[-1]<=t[0]:raise ValueError('No forward clock span')
            q=np.r_[0.,np.cumsum(dt*(i[:-1]+i[1:])/7200)]
            soc=1+q/model['c20_discharge_capacity_ah']
            rc=variable_resistance(t,i,np.full(len(dt),model['r1_ohm']),model['polarization_capacitance_f'],initial_v=model['r1_ohm']*.05)
            voltage=np.interp(soc,model['soc'],model['ocv_v'])+i*np.interp(soc,model['soc'],model['r0_ohm'])+rc['voltage_v']
            error=voltage-trace['voltage'];rmse=float(np.sqrt(np.mean(error**2)))
            time_rmse=float(np.sqrt(np.trapz(error**2,t)/(t[-1]-t[0])));maximum=float(np.max(abs(error)))
            throughput=float(np.trapz(abs(i),t)/3600)
            residual=float(np.max(abs(rc['residual_j'])))
            limits=plan['acceptance']
            gates=dict(time_error=time_rmse<=limits['time_rmse_v_max'],row_error=rmse<=limits['row_rmse_v_max'],
                       maximum_error=maximum<=limits['max_abs_v_max'],
                       soc_domain=float(soc.min())>=limits['soc_min_allowed'] and float(soc.max())<=limits['soc_max_allowed'],
                       excitation=throughput>=limits['absolute_throughput_ah_min'],rc_ledger=residual<=limits['rc_residual_j_max'])
            reports[name]=dict(accepted=all(gates.values()),gates=gates,rows=len(t),duration_s=float(t[-1]-t[0]),
                row_rmse_v=rmse,time_rmse_v=time_rmse,max_abs_v=maximum,bias_v=float(np.mean(error)),
                soc_range=[float(soc.min()),float(soc.max())],soc_outside_table_fraction=float(np.mean((soc<0)|(soc>1))),
                absolute_throughput_ah=throughput,rc_residual_j=residual,
                source_temperature_range_c=[float(trace['temperature_c'].min()),float(trace['temperature_c'].max())],
                counter_vs_integrated_charge_max_ah=float(np.max(abs(trace['ah']-trace['ah'][0]-q))))
            np.savez_compressed(output/(group+'.npz'),time_s=t,current_a=i,soc=soc,measured_voltage_v=trace['voltage'],predicted_voltage_v=voltage,
                                rc_energy_j=rc['capacitor_energy_j'],rc_heat_j=rc['resistor_heat_j'],rc_work_j=rc['branch_work_j'])
            ids=np.unique(np.r_[np.arange(0,len(t),max(1,len(t)//2000)),len(t)-1])
            curves.append(dict(id=name,split='Frozen final whole protocol',time_s=t[ids].tolist(),measured_voltage_v=trace['voltage'][ids].tolist(),
                               predicted_voltage_v=voltage[ids].tolist(),voltage_rmse_v=rmse))
        except (ValueError,KeyError) as error:
            reports[name]=dict(accepted=False,error=str(error),scope='Full input failed; no selected-prefix result substituted')
        save(output/'report.json',dict(accepted=all(r['accepted'] for r in reports.values()),scope=plan['scope'],cases=reports))
    result=dict(accepted=all(r['accepted'] for r in reports.values()),scope=plan['scope'],cases=reports,
                plan=str(path),parameters_unchanged=digest(Path(plan['profile_path']))==plan['profile_sha256'],
                full_electrothermal_validation=False,native_installed=False)
    save(output/'report.json',result)
    save(output/'status.json',dict(kind='electrical',run=output.name,model=plan['model_id'],status='frozen validation passed' if result['accepted'] else 'frozen validation failed',
        stage=plan['scope'],holdout='Only two predeclared PausCycl protocols opened; remaining final experiments sealed',cases=curves,
        assessment='No refit; whole inputs retained, charge integration independent of source Ah counter'))
    print(json.dumps(result,indent=2),flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    a=sub.add_parser('prepare')
    for name in ('profile','destination','output'):a.add_argument(name,type=Path)
    b=sub.add_parser('execute');b.add_argument('plan',type=Path)
    a=p.parse_args()
    if a.action=='prepare':print(prepare(a.profile,a.destination,a.output))
    else:execute(a.plan)
