"""Warm cylinder electrothermal fit with autonomous core-temperature feedback.

Retain model-specific warm R/OCV seeds; refit one common physical RC capacity,
then identify shell/core heat transfer from surface observations. Temperature
changes R, and the same fitted dU/dT enters reversible heat and terminal OCV.
No measured temperature feedback after initialization. Final files excluded.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import least_squares, minimize_scalar

from .characterization import load,first_counter_segment
from .cell_thermal import network,interval_operator,replay
from .polarization import ledger
from .shell_response import curve,ENTROPY_SOC
from .sources import save,digest
from .splits import Policy
from .warm_geometry import cylinder_prior


def fixed_warm_boundary(temperature_c):
    """Source admissibility, not a residual gate or temperature correction."""
    if not 20<=temperature_c[0]<=45:
        raise ValueError('Initial temperature outside declared warm domain20..45C')
    if np.min(temperature_c)<temperature_c[0]-5:
        raise ValueError('Source cools >5K below initial state without logged ambient; constant warm boundary unqualified')


def electrical(model,trace,temperature_k,entropy_mv):
    t=trace['time'];dt=np.diff(t);i=trace['current'];soc=trace['soc'];delta=temperature_k-model['reference_temperature_k']
    r0=np.exp(np.interp(soc,model['soc'],np.log(model['r0_reference_ohm']))-
              np.interp(soc,model['soc'],model['r0_alpha_per_k'])*delta)
    r1=model['r1_reference_ohm']*np.exp(-model['r1_alpha_per_k']*delta)
    c=model['capacitance_f'];decay=np.exp(-dt/(r1[1:]*c))
    matrix=np.zeros((2,len(t)));matrix[0]=1.;matrix[1,:-1]=-decay
    vp=solve_banded((1,0),matrix,np.r_[trace.get('initial_rc_v',0.),r1[1:]*i[1:]*(1-decay)],check_finite=False)
    # Reuse the same exact branch energy accounting with interval R and fixed C.
    from .polarization import _account
    account=_account(t,i,vp,r1[1:],c,'right_hold')
    entropy=np.interp(soc,ENTROPY_SOC,entropy_mv)*1e-3
    ocv=np.interp(soc,model['soc'],model['ocv_reference_v'])+entropy*delta
    ohmic=dt*i[1:]**2*r0[1:]
    return dict(voltage_v=ocv+i*r0+vp,heat_j=ohmic+account['resistor_heat_j'],
                ohmic_heat_j=ohmic,polarization_heat_j=account['resistor_heat_j'],
                rc_residual_j=float(max(abs(account['residual_j']))),entropy_v_k=entropy)


def simulate(p,row,model,layers=24):
    a=row['trace'];t=a['time'];dt=np.diff(t);key=tuple(p[:3])+(layers,)
    if row.get('_network_key')!=key:
        net=network(row['geometry'],*np.exp(p[:3]),layers=layers)
        row['_network_key']=key;row['_network']=net;row['_operator']=interval_operator(net,t)
    net=row['_network'];initial=a['temperature_c'][0]+273.15
    core=np.full(len(t),initial)
    previous_change=np.inf
    for iteration in range(60):
        heat=electrical(model,a,core,p[3:])
        reversible=dt*a['current'][1:]*(core[:-1]+core[1:])/2*(heat['entropy_v_k'][:-1]+heat['entropy_v_k'][1:])/2
        out=replay(net,t,heat['heat_j']+reversible,row['ambient_k'],initial,operator=row['_operator'])
        change=float(max(abs(out['core_k']-core)))
        if change<1e-6:break
        # Warm R(T) gives weak negative feedback: full fixed-point updates
        # converge faster. Damp only when the measured iteration error grows.
        core=.5*(core+out['core_k']) if change>previous_change else out['core_k']
        previous_change=change
    if change>=1e-6:raise ValueError('Autonomous electrothermal feedback did not converge')
    out.update(electrical=heat,reversible_heat_j=reversible,feedback_iterations=iteration+1)
    return out,net


def source_row(path,model,group,geometry):
    a=first_counter_segment(load(path));t=a['time'];i=a['current']
    fixed_warm_boundary(a['temperature_c'])
    q=np.r_[0.,np.cumsum(np.diff(t)*i[1:])/3600];error=float(max(abs(q-a['ah'])))
    if error>.01:raise ValueError('Incomplete current history: counter discrepancy '+str(error)+' Ah')
    # Drive files begin at the near-zero-current ramp after recharge: their
    # first sample need not be exactly zero. Permit only <=C/20 and <=1mAh
    # initial counter; explicitly retain the unpolarized/equilibrium prior.
    if abs(i[0])>.05*group['c20_discharge_capacity_ah'] or abs(a['counter_initial_ah'])>.001:
        raise ValueError('Initial electrical polarization unknown: starts under significant load')
    a['ah']=q;a['soc']=1+q/group['c20_discharge_capacity_ah']
    selected=np.r_[True,np.floor(t[1:]/10)!=np.floor(t[:-1]/10)]
    return dict(id=path.name,trace=a,geometry=geometry,ambient_k=float(a['temperature_c'][0]+273.15),
        selected=selected,check=(np.floor(t/300).astype(int)%5)==4,
        source=str(path),source_sha256=digest(path),counter_max_error_ah=error,
        counter_reset_cut_time_s=a['counter_reset_cut_time_s'],initial_current_a=float(i[0]),
        initial_rc_boundary='Unpolarized prior; first current <=C/20, initial source counter <=1mAh')


def run(profile_path,output,prior=None,continuous_fit=False,drive_fit=False):
    output.mkdir(parents=True,exist_ok=False)
    profile=json.loads(profile_path.read_text());profile=profile.get('parameters',profile)
    geometry,thermal_seed,physical_prior=cylinder_prior(profile['model_id'])
    policy=Policy(Path(profile['split_policy']['path']),Path(profile['source']),profile['model_id'])
    groups=[profile['temperature_groups'][k] for k in ('25degC','40degC')]
    for name in ('warm_shell_feedback.py','warm_geometry.py','cell_thermal.py','polarization.py','characterization.py','splits.py'):
        (output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    training=[]
    for group in groups:
        path=Path(group['sources'][1]);policy.allow_calibration_read(path)
        training.append(source_row(path,profile,group,geometry))
    reference=[float(np.median(r['trace']['temperature_c']))+273.15 for r in training];span=reference[1]-reference[0]
    g0,g1=groups
    model=dict(model_id=profile['model_id'],soc=g0['soc'],ocv_reference_v=g0['ocv_v'],
        reference_temperature_k=reference[0],r0_reference_ohm=g0['r0_ohm'],
        r0_alpha_per_k=(-np.log(np.array(g1['r0_ohm'])/g0['r0_ohm'])/span).tolist(),
        r1_reference_ohm=g0['r1_ohm'],r1_alpha_per_k=float(-np.log(g1['r1_ohm']/g0['r1_ohm'])/span),
        capacitance_f=float(np.sqrt(g0['polarization_capacitance_f']*g1['polarization_capacitance_f'])))
    training_rejections=[]
    if continuous_fit or drive_fit:
        for key,group in zip(('25degC','40degC'),groups):
            for path in sorted((Path(profile['source'])/'raw'/key).glob('*.mat')):
                if not (continuous_fit and any(w in path.name for w in ('Cap_1C_','Dis_1C_')) or
                        drive_fit and key=='25degC' and 'US06' in path.name):continue
                if policy.role(path)!='development_check':continue
                policy.allow_calibration_read(path)
                try:training.append(source_row(path,profile,group,geometry))
                except ValueError as error:training_rejections.append(dict(source=str(path),sha256=digest(path),reason=str(error)))
    save(output/'plan.json',dict(model_id=profile['model_id'],retained_profile=str(profile_path),retained_sha256=digest(profile_path),
        retained_coupled_seed=str(prior) if prior else None,retained_coupled_sha256=digest(prior) if prior else None,
        physical_prior=str(physical_prior) if physical_prior else None,physical_prior_sha256=digest(physical_prior) if physical_prior else None,
        extended_training='Previously seen development Cap1C now training; no independent validation claim' if continuous_fit else None,
        drive_training='25C US06 added to training; 40C US06 and other drive families remain development' if drive_fit else None,
        geometry=geometry,training=[dict(source=r['source'],sha256=r['source_sha256']) for r in training],
        reference_temperature_k=reference,final_files_opened=False,
        initial_boundary='Initial measured surface as uniform thermal state and constant unlogged bath proxy; initial SOC1/RC0',
        current='Right-held complete first source-counter phase; verify against source charge before accepting',
        coupled='Predicted core controls positive R(T), fixed C, same dU/dT in OCV and reversible heat',
        limitations=['No independently measured ambient','Nominal dimensions, casing priors','Cold groups not silently replaced by this warm candidate']))
    # Only current/voltage training outcomes select this common capacitor.
    def capacitance_cost(logc):
        m=dict(model,capacitance_f=float(np.exp(logc)));scores=[]
        for r in training:
            a=r['trace'];z=electrical(m,a,a['temperature_c']+273.15,np.zeros(5))
            mask=r['selected']&~r['check'];scores.append(np.mean((z['voltage_v'][mask]-a['voltage'][mask])**2))
        return float(np.mean(scores))
    cap=minimize_scalar(capacitance_cost,bounds=(np.log(10.),np.log(1e6)),method='bounded')
    if not cap.success:raise ValueError('Common-capacitance initialization failed')
    model['capacitance_f']=float(np.exp(cap.x));save(output/'electrical-seed.json',model)
    status=dict(kind='thermal',model=profile['model_id'],run=output.name,status='running',cases=[],
        stage='Autonomous core/shell feedback, warm HPPC and selected continuous loads',thermal_description='Model-specific cylinder with finite steel casing; predicted core drives impedance and reversible heat.',
        thermal_plot_title=profile['model_id']+': measured shell and coupled prediction',sensor_label='Calculated steel casing',bath_label='Initial-equilibrium bath proxy',
        holdout='Whole final protocols remain sealed')
    save(output/'status.json',status)
    link=Path('data/calibration/model-electrical-live/status.json');tmp=link.with_name('status.warm.tmp');tmp.unlink(missing_ok=True);tmp.symlink_to((output/'status.json').resolve());tmp.replace(link)
    evaluations=0;last=0.
    def publish(p,collection):
        status['cases']=[curve(r,simulate(p,r,model)[0]) for r in collection];status['evaluations']=evaluations
        status['current_parameters']=p.tolist()
        save(output/'status.json',status)
    def fit(full,initial):
        def residual(p):
            nonlocal evaluations,last
            parts=[]
            for r in training:
                out,_=simulate(p,r,model);a=r['trace'];mask=r['selected']&(True if full else ~r['check']);scale=np.sqrt(mask.sum())
                parts.extend([(out['shell_k'][mask]-273.15-a['temperature_c'][mask])/scale,
                    20*(out['electrical']['voltage_v'][mask]-a['voltage'][mask])/scale])
            parts.extend([.1*np.diff(p[3:]),.02*p[3:]])
            evaluations+=1
            if time.monotonic()-last>15:publish(p,training);last=time.monotonic()
            return np.concatenate(parts)
        result=least_squares(residual,initial,bounds=(np.r_[np.log([.8e6,.1,1.]),np.full(5,-.5)],
            np.r_[np.log([4e6,20.,200.]),np.full(5,.5)]),max_nfev=80,diff_step=1e-4,x_scale='jac')
        if not result.success:raise ValueError('Coupled warm fit did not converge')
        return result.x
    initial=thermal_seed if prior is None else np.array(json.loads(prior.read_text())['thermal_parameters'])
    p=fit(False,initial);p=fit(True,p)
    frozen=dict(model_id=profile['model_id'],qualification='candidate',native_installed=False,geometry=geometry,
        thermal_parameters=p.tolist(),electrical=model,source_plan=str(output/'plan.json'),
        scope='Warm complete first-counter histories; conditional initial-equilibrium bath; autonomous internal temperature feedback')
    save(output/'frozen-candidate.json',frozen)
    checks=[];rejected=training_rejections
    for key,group in zip(('25degC','40degC'),groups):
        for path in sorted((Path(profile['source'])/'raw'/key).glob('*.mat')):
            if path.name in {r['id'] for r in training}:continue
            if policy.role(path)!='development_check' or not any(w in path.name for w in ('UDDS','HWFET','US06','Mixed','Cap_1C','Dis_','LA92','PausCycl')):continue
            policy.allow_calibration_read(path)
            try:checks.append(source_row(path,profile,group,geometry))
            except ValueError as error:rejected.append(dict(source=str(path),sha256=digest(path),reason=str(error)))
    save(output/'input-rejections.json',rejected);reports=[];status['cases']=[]
    for role,collection in (('fit',training),('development_check',checks)):
        for r in collection:
            out,net=simulate(p,r,model);fine,_=simulate(p,r,model,layers=48);a=r['trace'];e=out['shell_k']-273.15-a['temperature_c'];v=out['electrical']['voltage_v']-a['voltage']
            item=dict(id=r['id'],split=role,shell_rmse_k=float(np.sqrt(np.mean(e**2))),shell_max_abs_k=float(max(abs(e))),
                voltage_rmse_v=float(np.sqrt(np.mean(v*v))),voltage_max_abs_v=float(max(abs(v))),core_max_c=float(max(out['core_k'])-273.15),
                thermal_max_residual_j=float(max(abs(out['residual_j']))),thermal_total_residual_j=float(sum(out['residual_j'])),
                radial_doubling_max_k=float(max(abs(out['shell_k']-fine['shell_k']))),rc_residual_j=out['electrical']['rc_residual_j'],
                feedback_iterations=out['feedback_iterations'],counter_max_error_ah=r['counter_max_error_ah'],
                counter_reset_cut_time_s=r['counter_reset_cut_time_s'],initial_current_a=r['initial_current_a'])
            reports.append(item);status['cases'].append(curve(r,out));save(output/'report.json',reports);save(output/'status.json',status);print(json.dumps(item),flush=True)
            for k in ('_operator','_network'):r.pop(k,None)
    status.update(status='warm coupled candidate evaluated',stage='All admissible unsealed warm development phases checked')
    save(output/'status.json',status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('profile',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--prior',type=Path);p.add_argument('--continuous-fit',action='store_true');p.add_argument('--drive-fit',action='store_true')
    a=p.parse_args();run(a.profile,a.output,a.prior,a.continuous_fit,a.drive_fit)
