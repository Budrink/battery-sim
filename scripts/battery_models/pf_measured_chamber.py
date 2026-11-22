"""Replay already assessed PF cases with the publisher's measured chamber.

All physical coefficients remain frozen. Input history is complete as declared
by the earlier audit; missing chamber channels are recorded, not invented.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from .characterization import load
from .electrical_campaign import row
from .shell_response import prepare
from .cell_thermal import network,interval_operator,replay
from .sources import digest,save
from .splits import Policy


def chamber_rejection(raw_time, chamber, initial_shell_c):
    """Conservative input screen; a rejected trace is retained as unresolved."""
    if len(raw_time)!=len(chamber) or not np.isfinite(chamber).all():
        return 'Invalid chamber field'
    duplicate=np.flatnonzero(np.diff(raw_time)==0)
    if len(duplicate) and np.any(chamber[duplicate]!=chamber[duplicate+1]):
        return 'Ambiguous chamber at duplicate time'
    if np.ptp(chamber)==0 and abs(chamber[0]-initial_shell_c)>5:
        return 'Constant chamber conflicts with initial shell by >5 K; boundary unqualified'
    return None


def run(output,monitor=None):
    output.mkdir(parents=True,exist_ok=False)
    old=Path('data/calibration/model-pf-shell-20261120-r1')
    frozen=json.loads((old/'frozen-candidate.json').read_text())
    old_report=json.loads((old/'report.json').read_text())
    inventory=Path('data/development/pf-full-input-thermal-audit-20261120-r1/report.json')
    paths=json.loads(inventory.read_text())
    electrical_path=Path('examples/battery-models/panasonic-ncr18650pf-electrical-v2.json')
    electrical=json.loads(electrical_path.read_text())['parameters']
    policy=Policy(Path(electrical['split_policy']['path']),Path(electrical['source']),electrical['model_id'])
    save(output/'plan.json',dict(prior=str(old/'frozen-candidate.json'),prior_sha256=digest(old/'frozen-candidate.json'),
        report_sha256=digest(old/'report.json'),inventory_sha256=digest(inventory),
        electrical_sha256=digest(electrical_path),
        boundary='Publisher Chamber_Temp_degC, linearly sampled interval midpoint',
        interpolation='Current right-held; chamber midpoint; no fitted offsets',
        screen='Reject nonfinite/ambiguous chamber and constant values differing from initial shell by >5K; rejected cases unresolved',
        initial='Core and shell start at first observed shell temperature, inherited assumption',
        scope='Previously exposed PF shell cases only; all coefficients frozen; no final reserves opened'))
    for name in ('pf_measured_chamber.py','cell_thermal.py','shell_response.py'):
        (output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    state=dict(kind='thermal',model='Panasonic NCR18650PF',run=output.name,status='running',
        stage='Frozen PF shell replay with measured chamber',cases=[],
        thermal_description='Measured chamber boundary, frozen finite cylindrical casing/core',
        sensor_label='Predicted casing',bath_label='Measured chamber',holdout='Existing assessed cases only; no new final data')
    if monitor:
        monitor.parent.mkdir(parents=True,exist_ok=True)
        link=monitor.with_suffix('.next');link.symlink_to((output/'status.json').resolve());link.replace(monitor)
    reports=[];excluded=[]
    for index,old_case in enumerate(old_report):
        matches=[Path(r['path']) for r in paths if Path(r['path']).name==old_case['id'] and old_case['group'] in Path(r['path']).parts]
        if len(matches)!=1:
            excluded.append(dict(id=old_case['id'],reason='Ambiguous source identity'));continue
        path=matches[0];policy.allow_calibration_read(path)
        raw=loadmat(path,simplify_cells=True)['meas']
        if 'Chamber_Temp_degC' not in raw:
            excluded.append(dict(id=old_case['id'],reason='No measured chamber field'));continue
        t_raw=np.asarray(raw['Time'],float).reshape(-1);bath_raw=np.asarray(raw['Chamber_Temp_degC'],float).reshape(-1)
        reason=chamber_rejection(t_raw,bath_raw,float(np.asarray(raw['Battery_Temp_degC']).reshape(-1)[0]))
        if reason:
            excluded.append(dict(id=old_case['id'],reason=reason));continue
        a=load(path);t=a['time'].copy();bath=np.interp(t,t_raw,bath_raw)+273.15;t-=t[0];a['time']=t
        a['current_interpolation']='right_hold';a['ah']=np.r_[0.,np.cumsum(np.diff(t)*a['current'][1:])/3600]
        r=row(path.name,a);group=dict(electrical['temperature_groups'][old_case['group']]);group['rc_branches']=[dict(resistance_ohm=group['r1_ohm'],tau_s=group['tau_s'])]
        prepare([r],group)
        p=np.array(frozen['parameters']);p[2]=frozen['fixture_log_h'][old_case['group']]
        ent=np.interp((r['soc'][:-1]+r['soc'][1:])/2,np.linspace(0,1,5),p[3:])*1e-3
        dt=np.diff(t);last=None
        for layers in (24,48):
            net=network(frozen['geometry'],*np.exp(p[:3]),layers=layers);operator=interval_operator(net,t)
            core=np.full(len(dt),a['temperature_c'][0]+273.15)
            for iteration in range(30):
                heat=r['heat']['heat_j']+dt*a['current'][1:]*core*ent
                result=replay(net,t,heat,bath,a['temperature_c'][0]+273.15,operator=operator)
                next_core=(result['core_k'][:-1]+result['core_k'][1:])/2
                if np.max(abs(next_core-core))<1e-7:break
                core=next_core
            else:raise ValueError('Thermal feedback failed '+path.name)
            if layers==24:last=result
        err=last['shell_k']-273.15-a['temperature_c']
        info=dict(id=path.name,source=str(path),source_sha256=digest(path),group=old_case['group'],split=old_case['split'],
            observed_shell_rmse_k=float(np.sqrt(np.mean(err**2))),previous_constant_boundary_rmse_k=old_case['shell_rmse_k'],
            shell_max_abs_k=float(max(abs(err))),radial_doubling_max_k=float(max(abs(last['shell_k']-result['shell_k']))),
            thermal_max_residual_j=float(max(abs(last['residual_j']))),chamber_min_c=float(min(bath)-273.15),
            chamber_max_c=float(max(bath)-273.15),current_peak_a=float(max(abs(a['current']))))
        reports.append(info)
        ids=np.unique(np.linspace(0,len(t)-1,min(1600,len(t))).astype(int))
        state['cases'].append(dict(id=path.name,split=old_case['split'],time_s=t[ids].tolist(),current_a=a['current'][ids].tolist(),
            measured_c=a['temperature_c'][ids].tolist(),predicted_c=(last['shell_k'][ids]-273.15).tolist(),
            core_c=(last['core_k'][ids]-273.15).tolist(),bath_c=(bath[ids]-273.15).tolist()))
        state.update(stage=f'Frozen measured-chamber replay {index+1}/{len(old_report)}',assessment=f"{path.name}: RMS {info['observed_shell_rmse_k']:.3f}K")
        save(output/'status.json',state);save(output/'report.json',reports);save(output/'excluded.json',excluded)
        print(path.name,info['observed_shell_rmse_k'],flush=True)
    state.update(status='measured-chamber check complete',stage='Frozen replay; no refitting')
    save(output/'status.json',state);save(output/'excluded.json',excluded)
    save(output/'completion.json',dict(cases=len(reports),excluded=len(excluded),native_installed=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('output',type=Path);ap.add_argument('--monitor',type=Path)
    args=ap.parse_args();run(args.output,args.monitor)
