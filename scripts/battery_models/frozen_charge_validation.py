"""Frozen warm HG2 charge checks with preceding-drive state initialization."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from .characterization import load
from .polarization import variable_resistance
from .sources import digest,save
from .frozen_aging_validation import content_hash
from .frozen_electrical_validation import verify


def prepare(profile_path,destination,output,charge_numbers=(11,12,13)):
    profile=json.loads(profile_path.read_text());params=profile['parameters']
    if profile['model_id']!='lg-inr18650hg2':raise ValueError('HG2 profile required')
    source=Path(params['source']);policy_path=Path(params['split_policy']['path']);policy=json.loads(policy_path.read_text())
    rows=[r for r in policy['files'] if '/25degC/' in r['path']]
    pairs=[]
    if not charge_numbers or len(set(charge_numbers))!=len(charge_numbers) or any(n not in (11,12,13,14,15) for n in charge_numbers):
        raise ValueError('Select distinct documented drive/charge pairs 11..15')
    for number in charge_numbers:
        charge=next(r for r in rows if '_Charge'+str(number)+'.mat' in r['path'])
        preceding=next(r for r in rows if '_Mixed'+str(number-7)+'_' in r['path'])
        if charge['role']!='final_validation' or charge['previously_scored'] or preceding['role']!='development_check':
            raise ValueError('Unexpected pair roles')
        pairs.append(dict(charge=charge,preceding=preceding))
    selected={p['charge']['path'] for p in pairs}
    for path in destination.glob('*.access.json'):
        receipt=json.loads(path.read_text())
        if selected.intersection(x for x in receipt.get('files',[]) if isinstance(x,str)):
            raise ValueError('Final charge protocol already exposed')
    files=[r for pair in pairs for r in pair.values()]
    for row in files:
        if digest(source/row['path'])!=row['sha256']:raise ValueError('Source changed')
    readme=source/'raw/Readme file - Description of Experimental Tests.txt'
    code=[Path(__file__),Path(__file__).with_name('frozen_electrical_validation.py'),Path(__file__).with_name('characterization.py'),Path(__file__).with_name('polarization.py')]
    plan=dict(model_id=profile['model_id'],profile_path=str(profile_path),profile_sha256=digest(profile_path),
        policy_path=str(policy_path),policy_sha256=digest(policy_path),source=str(source),files=files,pairs=pairs,
        readme=str(readme),readme_sha256=digest(readme),code={str(p):digest(p) for p in code},output=str(output),
        scope=f'{len(pairs)} previously unopened charge protocols at nominal 25 C; same physical source cell, not thermal/aging or independent-cell validation',
        initial_condition='Before preceding full drive: SOC=1, Vp=R1*0.05 A from README charge boundary. Integrate all drive current; carry state through timestamped idle gap. No voltage-derived or target-fitted SOC.',
        idle_boundary='Gap 0..600 s, both endpoint currents <=0.1 A; otherwise boundary gate fails. Input time inferred from original TimeStamp, no graph alignment.',
        current_convention=params['temperature_groups']['25degC'].get('current_interpolation','linear')+' current; original C20 capacity; entire charge including CV, no counter resets in model',
        acceptance=dict(time_rmse_v_max=.05,row_rmse_v_max=.075,max_abs_v_max=.25,soc_min_allowed=-.03,soc_max_allowed=1.03,
                        positive_charge_ah_min=1.5,rc_residual_j_max=1e-6),
        after_opening='No refit; future tuning spends independence',created_at=datetime.now(timezone.utc).isoformat())
    destination.mkdir(parents=True,exist_ok=True);path=destination/(content_hash(plan)+'.json')
    with path.open('x') as f:json.dump(plan,f,indent=2);f.write('\n')
    return path


def clock_start(path):
    stamp=loadmat(path,simplify_cells=True)['meas']['TimeStamp'][0]
    return datetime.strptime(str(stamp),'%m/%d/%Y %I:%M:%S %p').replace(tzinfo=timezone.utc).timestamp()


def predict(model,trace,soc0,vp0):
    t=trace['time'];i=trace['current'];law=model.get('current_interpolation','linear')
    if law not in ('linear','right_hold'):raise ValueError('Unknown current law')
    interval_i=i[1:] if law=='right_hold' else (i[:-1]+i[1:])/2
    q=np.r_[0.,np.cumsum(np.diff(t)*interval_i/3600)]
    soc=soc0+q/model['c20_discharge_capacity_ah']
    rc=variable_resistance(t,i,np.full(len(t)-1,model['r1_ohm']),model['polarization_capacitance_f'],initial_v=vp0,interpolation=law)
    v=np.interp(soc,model['soc'],model['ocv_v'])+i*np.interp(soc,model['soc'],model['r0_ohm'])+rc['voltage_v']
    return soc,rc,v,q


def execute(plan_path):
    plan=verify(plan_path);output=Path(plan['output']);output.mkdir(parents=True,exist_ok=False)
    save(output/'plan.json',plan)
    frozen=output/'frozen-profile.json';frozen.write_bytes(Path(plan['profile_path']).read_bytes())
    if digest(frozen)!=plan['profile_sha256']:raise ValueError('Profile changed before source access')
    archive=output/'frozen-source';archive.mkdir()
    for name,expected in plan['code'].items():
        target=archive/Path(name).name;target.write_bytes(Path(name).read_bytes())
        if digest(target)!=expected:raise ValueError('Code changed before source access')
    receipt=dict(plan=str(plan_path),profile_sha256=plan['profile_sha256'],files=[p['charge']['path'] for p in plan['pairs']],
                 opened_at=datetime.now(timezone.utc).isoformat(),interpretation='Targets exposed from now, even if decoding or boundary gate fails')
    with plan_path.with_suffix('.access.json').open('x') as f:json.dump(receipt,f,indent=2);f.write('\n')
    save(output/'observation-access.json',receipt)
    model=json.loads(frozen.read_text())['parameters']['temperature_groups']['25degC']
    reports={};curves=[]
    for pair in plan['pairs']:
        key=pair['charge']['path'];a=Path(plan['source'])/pair['preceding']['path'];b=Path(plan['source'])/key
        previous=load(a);trace=load(b)
        ps,pr,_,_=predict(model,previous,1.,model['r1_ohm']*.05)
        gap=clock_start(b)-clock_start(a)-(previous['time'][-1]-previous['time'][0])
        boundary=0<=gap<=600 and max(abs(previous['current'][-1]),abs(trace['current'][0]))<=.1
        if gap<0:raise ValueError('Overlapping source clocks; do not shift inputs')
        soc,rc,v,q=predict(model,trace,ps[-1],pr['voltage_v'][-1]*np.exp(-gap/model['tau_s']))
        t=trace['time'];error=v-trace['voltage'];row_rmse=float(np.sqrt(np.mean(error**2)))
        time_rmse=float(np.sqrt(np.trapz(error**2,t)/(t[-1]-t[0])));maximum=float(np.max(abs(error)))
        limits=plan['acceptance'];residual=float(np.max(abs(rc['residual_j'])))
        gates=dict(boundary=boundary,time_error=time_rmse<=limits['time_rmse_v_max'],row_error=row_rmse<=limits['row_rmse_v_max'],
            maximum_error=maximum<=limits['max_abs_v_max'],soc_domain=soc.min()>=limits['soc_min_allowed'] and soc.max()<=limits['soc_max_allowed'],
            excitation=q[-1]>=limits['positive_charge_ah_min'],rc_ledger=residual<=limits['rc_residual_j_max'])
        gates={k:bool(v) for k,v in gates.items()}
        reports[key]=dict(accepted=all(gates.values()),gates=gates,row_rmse_v=row_rmse,time_rmse_v=time_rmse,max_abs_v=maximum,
            soc_range=[float(soc.min()),float(soc.max())],initial_soc_from_preceding_drive=float(ps[-1]),idle_gap_s=float(gap),
            boundary_current_a=[float(previous['current'][-1]),float(trace['current'][0])],net_charge_ah=float(q[-1]),rc_residual_j=residual,
            source_temperature_range_c=[float(trace['temperature_c'].min()),float(trace['temperature_c'].max())],
            rows=len(t),duration_s=float(t[-1]-t[0]))
        np.savez_compressed(output/(Path(key).stem+'.npz'),time_s=t,current_a=trace['current'],soc=soc,measured_voltage_v=trace['voltage'],predicted_voltage_v=v)
        ids=np.unique(np.r_[np.arange(0,len(t),max(1,len(t)//2000)),len(t)-1])
        curves.append(dict(id=key,split='Frozen final charge protocol',time_s=t[ids].tolist(),measured_voltage_v=trace['voltage'][ids].tolist(),
                           predicted_voltage_v=v[ids].tolist(),voltage_rmse_v=row_rmse))
    unchanged=digest(Path(plan['profile_path']))==plan['profile_sha256']
    result=dict(accepted=unchanged and all(r['accepted'] for r in reports.values()),scope=plan['scope'],cases=reports,plan=str(plan_path),
        parameters_unchanged=unchanged,native_installed=False,full_electrothermal_validation=False)
    save(output/'report.json',result)
    save(output/'status.json',dict(kind='electrical',run=output.name,model=plan['model_id'],status='frozen validation passed' if result['accepted'] else 'frozen validation failed',
        stage=plan['scope'],cases=curves,holdout=f'{len(reports)} charge protocols opened with frozen parameters; remaining final files sealed',
        assessment='Initial SOC and RC propagated from preceding drive current; no fitting or voltage correction'))
    print(json.dumps(result,indent=2),flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    a=sub.add_parser('prepare')
    for key in ('profile','destination','output'):a.add_argument(key,type=Path)
    a.add_argument('--charge-numbers',type=int,nargs='+',default=[11,12,13])
    b=sub.add_parser('execute');b.add_argument('plan',type=Path)
    a=p.parse_args()
    if a.action=='prepare':print(prepare(a.profile,a.destination,a.output,a.charge_numbers))
    else:execute(a.plan)
