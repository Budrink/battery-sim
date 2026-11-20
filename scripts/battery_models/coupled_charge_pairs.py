"""Frozen warm shell/core checks over complete drive, idle and recharge pairs.

Original calendar timestamps select the preceding drive. No SOC, polarization
or thermal resets at recharge. Only original unsealed files are read.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from .characterization import load
from .source_clock import clock_start
from .splits import Policy
from .sources import save,digest
from . import warm_shell_feedback as cylinder,turnigy_thermal as pouch
from .shell_response import curve
from .mcmaster_charge import read_charge

JOBS=(
 ('lg-inr18650hg2-electrical-v5','model-hg2-warm-shell-20261120-r2'),
 ('samsung-inr21700-30t-electrical-v2','model-samsung-warm-shell-20261120-r4'),
 ('turnigy-graphene-5000mah-65c-electrical-v2','model-turnigy-warm-shell-20261120-r3'))


def join_drive_charge(a,b,gap,capacity):
    if gap<0 or capacity<=0:raise ValueError('Forward idle gap and positive capacity required')
    at=a['time']-a['time'][0];bt=b['time']-b['time'][0]+at[-1]+gap
    # Distinct endpoints retain an exactly zero-current idle, including when
    # the first recorded recharge current is small but nonzero.
    joined=dict(time=np.r_[at,at[-1],bt[0],bt],current=np.r_[a['current'],0.,0.,b['current']],
        temperature_c=np.r_[a['temperature_c'],a['temperature_c'][-1],b['temperature_c'][0],b['temperature_c']],
        voltage=np.r_[a['voltage'],a['voltage'][-1],b['voltage'][0],b['voltage']],initial_rc_v=a.get('initial_rc_v',0.))
    q=np.r_[0.,np.cumsum(np.diff(joined['time'])*joined['current'][1:])/3600]
    joined['soc']=a['soc'][0]+q/capacity
    return joined,len(at)+2


def run(output):
    output.mkdir(parents=True,exist_ok=False);reports=[];failures=[];plans=[]
    save(output/'plan.json',dict(jobs=JOBS,selection='All unsealed warm charge files with prior complete recorded drive at 0..600s idle gap',
        initialization='Only original drive start; retain all state through zero-current timestamped gap and recharge',
        input_gates='Endpoints <=0.1A; current/counter discrepancy <=0.01Ah per file; original source hashes',
        charge_input='Original CSV step boundaries; declared initial CC segment, linear current inside phases resolved to <=1s. Surface targets interpolated on original source clock.',
        thermal='Same constant initial-equilibrium bath as frozen warm model; no measured-T feedback',final_opened=False,refit=False))
    for name in ('coupled_charge_pairs.py','source_clock.py','mcmaster_charge.py','warm_shell_feedback.py','turnigy_thermal.py','polarization.py','cell_thermal.py'):
        (output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    status=dict(kind='thermal',run=output.name,status='running',cases=[],stage='Continuous drive/recharge checks',
        thermal_description='No state resets at charge; original calendar clock; frozen cylinder/pouch models',
        thermal_plot_title='Drive and subsequent recharge',sensor_label='Calculated casing',bath_label='Initial equilibrium prior')
    for profile_name,thermal_name in JOBS:
        path=Path('examples/battery-models')/(profile_name+'.json');wrapper=json.loads(path.read_text());profile=wrapper.get('parameters',wrapper)
        thermal_path=Path('data/calibration')/thermal_name/'frozen-candidate.json';thermal=json.loads(thermal_path.read_text())
        policy=Policy(Path(profile['split_policy']['path']),Path(profile['source']),profile['model_id']);is_pouch=profile['model_id'].startswith('turnigy')
        manifest=json.loads((policy.source/'source-manifest.json').read_text());manifest['root']=str(policy.source)
        plans.append(dict(model_id=profile['model_id'],electrical=str(path),electrical_sha256=digest(path),thermal=str(thermal_path),thermal_sha256=digest(thermal_path)))
        for group,g in profile['temperature_groups'].items():
            if float(group.replace('degC','').replace('n','-').strip()) not in (25.,40.):continue
            files=[policy.source/r['path'] for r in policy.document['files'] if r['role']!='final_validation' and group in Path(r['path']).parts]
            charges=[p for p in files if '_Charge' in p.name and p.suffix=='.mat']
            drives=[]
            for p in files:
                if p.suffix!='.mat' or not any(x in p.name for x in ('Mixed','UDDS','HWFET','US06','LA92')):continue
                try:
                    policy.allow_calibration_read(p);a=load(p);start=clock_start(p)
                    drives.append((start+a['time'][-1]-a['time'][0],p))
                except (ValueError,KeyError,IndexError) as e:failures.append(dict(path=str(p),reason=str(e)))
            for charge in charges:
                try:
                    policy.allow_calibration_read(charge);b=read_charge(charge,manifest);start=clock_start(charge)
                    options=[(start-end,p) for end,p in drives if 0<=start-end<=600]
                    if not options:raise ValueError('No complete preceding drive within declared 600s boundary')
                    gap,preceding=min(options,key=lambda r:r[0])
                    if is_pouch:r=pouch.source(preceding,policy,g)
                    else:r=cylinder.source_row(preceding,profile,g,thermal['geometry'])
                    if r['trace'].get('counter_reset_cut_time_s') is not None:raise ValueError('Drive would truncate at counter reset before charge')
                    a=r['trace'];cylinder.fixed_warm_boundary(b['temperature_c'])
                    if max(abs(a['current'][-1]),abs(b['current'][0]))>.1:raise ValueError('Unlogged loaded interval before charge')
                    q=np.r_[0.,np.cumsum(np.diff(b['time'])*b['current'][1:])/3600]
                    error=b['counter_max_error_ah']
                    if error>.01:raise ValueError('Recharge input/counter disagreement '+str(error)+' Ah')
                    joined,n=join_drive_charge(a,b,gap,g['c20_discharge_capacity_ah']);r['trace']=joined;r['id']=preceding.name+' + '+charge.name
                    if is_pouch:out=pouch.simulate(np.array(thermal['parameters']),r,thermal['electrical'])
                    else:out,_=cylinder.simulate(np.array(thermal['thermal_parameters']),r,thermal['electrical'])
                    e=out['shell_k'][n:]-273.15-b['temperature_c'];v=out['electrical']['voltage_v'][n:]-b['voltage']
                    item=dict(model_id=profile['model_id'],id=r['id'],group=group,split='development continuous recharge',
                        gap_s=float(gap),charge_counter_error_ah=error,charge_csv=b['source'],charge_csv_sha256=b['source_sha256'],max_input_step_s=b['max_input_step_s'],net_recharge_ah=float(q[-1]),substantial_recharge=bool(q[-1]>.5),charge_shell_rmse_k=float(np.sqrt(np.mean(e*e))),
                        charge_shell_max_abs_k=float(max(abs(e))),charge_voltage_rmse_v=float(np.sqrt(np.mean(v*v))),
                        soc_range=[float(min(joined['soc'])),float(max(joined['soc']))],
                        thermal_max_residual_j=float(max(abs(out['residual_j']))),rc_max_residual_j=out['electrical']['rc_residual_j'])
                    reports.append(item);status['model']=profile['model_id'];status['cases'].append(curve(r,out));print(item,flush=True)
                except (ValueError,KeyError,IndexError) as e:failures.append(dict(path=str(charge),reason=str(e)))
                save(output/'report.json',reports);save(output/'input-rejections.json',failures);save(output/'status.json',status)
    save(output/'seeds.json',plans);status.update(status='all unsealed warm drive/recharge pairs assessed');save(output/'status.json',status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);run(p.parse_args().output)
