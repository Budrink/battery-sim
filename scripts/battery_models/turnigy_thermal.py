"""Turnigy pouch thermal response without inventing single-cell dimensions.

Published dimensions describe the 3S pack. Fit total core/film capacities and
through-thickness/environment conductances of a symmetric slab, not material
k, Cv or h. Original step-clock electrical boundary is retained. Unlogged
ambient and initial core equilibrium remain explicit conditional assumptions.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from scipy.optimize import least_squares

from .turnigy import read, MODEL
from .splits import Policy
from .cell_thermal import effective_pouch, interval_operator, replay
from .warm_shell_feedback import electrical,fixed_warm_boundary
from .shell_response import curve
from .sources import save, digest


def simulate(p,row,model,layers=24):
    key=tuple(p[:4])+(layers,);a=row['trace'];t=a['time'];dt=np.diff(t)
    if row.get('_key')!=key:
        c,g,h,film=np.exp(p[:4]);net=effective_pouch(c,film,g,h,layers)
        row.update(_key=key,_network=net,_operator=interval_operator(net,t))
    net=row['_network'];initial=a['temperature_c'][0]+273.15;core=np.full(len(t),initial)
    previous=np.inf
    for it in range(60):
        q=electrical(model,a,core,p[4:]);entropy=(q['entropy_v_k'][1:]+q['entropy_v_k'][:-1])/2
        reverse=dt*a['current'][1:]*(core[1:]+core[:-1])/2*entropy
        out=replay(net,t,q['heat_j']+reverse,row['ambient_k'],initial,operator=row['_operator'])
        change=float(max(abs(out['core_k']-core)))
        if change<1e-6:break
        core=.5*(core+out['core_k']) if change>previous else out['core_k'];previous=change
    if change>=1e-6:raise ValueError('Pouch electrothermal feedback failed')
    out.update(electrical=q,reversible_heat_j=reverse)
    return out


def source(path,policy,group):
    a=read(path,policy);b=a['initial_boundary'];t=a['time'];i=a['current']
    fixed_warm_boundary(a['temperature_c'])
    q=a['ah'][0]+np.r_[0.,np.cumsum(np.diff(t)*i[1:])/3600]
    error=float(max(abs(q-a['ah'])))
    if error>.01:raise ValueError('Unclosed current history '+str(error)+' Ah')
    a.update(ah=q,soc=1+q/group['c20_discharge_capacity_ah'])
    # Initial capacitor voltage from the declared original constant-current
    # step, not fitted to initial terminal voltage or a later target.
    a['initial_rc_v']=group['r1_ohm']*b['current_a']*(-np.expm1(-b['elapsed_cc_s']/group['tau_s']))
    select=np.r_[True,np.floor(t[1:]/10)!=np.floor(t[:-1]/10)]
    return dict(id=path.name,trace=a,selected=select,check=(np.floor(t/300).astype(int)%5)==4,
        source=str(path),source_sha256=digest(path),ambient_k=float(a['temperature_c'][0]+273.15),
        counter_error_ah=error,initial_boundary=b)


def run(profile_path,output):
    output.mkdir(parents=True,exist_ok=False)
    value=json.loads(profile_path.read_text());profile=value.get('parameters',value)
    if profile['model_id']!=MODEL:raise ValueError('Turnigy seed required')
    policy=Policy(Path(profile['split_policy']['path']),Path(profile['source']),MODEL)
    groups=[profile['temperature_groups'][k] for k in ('25 degC','40 degC')]
    g0,g1=groups;reference=298.15;span=15.
    model=dict(model_id=MODEL,soc=g0['soc'],ocv_reference_v=g0['ocv_v'],reference_temperature_k=reference,
        r0_reference_ohm=g0['r0_ohm'],r0_alpha_per_k=(-np.log(np.array(g1['r0_ohm'])/g0['r0_ohm'])/span).tolist(),
        r1_reference_ohm=g0['r1_ohm'],r1_alpha_per_k=float(-np.log(g1['r1_ohm']/g0['r1_ohm'])/span),
        capacitance_f=float(np.sqrt(g0['polarization_capacitance_f']*g1['polarization_capacitance_f'])))
    rows=[];rejected=[]
    for key,group in zip(('25 degC','40 degC'),groups):
        for path in sorted((policy.source/'raw'/key).glob('*.mat')):
            if policy.role(path)=='final_validation' or not any(k in path.name for k in ('HPPC','Dis_','UDDS','US06','HWFET','Mixed')):continue
            try:
                r=source(path,policy,group)
                # A common fixed capacitor must also define the initial state.
                b=r['initial_boundary'];temp=r['trace']['temperature_c'][0]+273.15
                rr=model['r1_reference_ohm']*np.exp(-model['r1_alpha_per_k']*(temp-reference))
                r['trace']['initial_rc_v']=rr*b['current_a']*(-np.expm1(-b['elapsed_cc_s']/(rr*model['capacitance_f'])))
                r['role']='fit' if path==Path(group['sources'][1]) or 'Dis_0p5C_' in path.name else 'development_check';rows.append(r)
            except ValueError as e:rejected.append(dict(source=str(path),reason=str(e)))
    for name in ('turnigy_thermal.py','turnigy.py','cell_thermal.py','warm_shell_feedback.py','polarization.py'):
        (output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    save(output/'plan.json',dict(model_id=MODEL,retained_electrical=str(profile_path),sha256=digest(profile_path),
        geometry='Effective planar slab; no single-cell dimensions inferred from 3S pack dimensions',
        unknown_geometry=True,parameters='Ccore,Cfilm [J/K], Gthickness,Gbath [W/K], entropy [mV/K]',
        source_rows=[dict(source=r['source'],sha256=r['source_sha256'],role=r['role'],initial_boundary=r['initial_boundary']) for r in rows],
        thermal_boundary='Initial surface=initial core and fixed bath proxy. Initial core gradient under short source CC prefix unknown.',
        no_native_promotion=True,final_files_opened=False))
    save(output/'input-rejections.json',rejected)
    training=[r for r in rows if r['role']=='fit']
    if len(training)<3:raise ValueError('Insufficient diverse training protocols')
    status=dict(kind='thermal',model=MODEL,run=output.name,status='running',cases=[],stage='Pouch core/film capacities and through-thickness transfer',
        thermal_description='Effective planar pouch; measured film temperature, calculated core, unknown fixed bath.',
        thermal_plot_title='Turnigy pouch: surface response',sensor_label='Calculated film',bath_label='Initial-equilibrium bath proxy',holdout='Whole final protocols sealed')
    last=0.;evaluations=0
    def publish(p,collection):
        status.update(cases=[curve(r,simulate(p,r,model)) for r in collection],evaluations=evaluations,current_parameters=p.tolist())
        save(output/'status.json',status)
    def fit(full,start):
        def residual(p):
            nonlocal last,evaluations
            parts=[]
            for r in training:
                a=r['trace'];out=simulate(p,r,model);mask=r['selected']&(True if full else ~r['check']);scale=np.sqrt(mask.sum())
                parts.extend([(out['shell_k'][mask]-273.15-a['temperature_c'][mask])/scale,
                    20*(out['electrical']['voltage_v'][mask]-a['voltage'][mask])/scale])
            parts.extend([.1*np.diff(p[4:]),.02*p[4:]])
            evaluations+=1
            if time.monotonic()-last>15:publish(p,training);last=time.monotonic()
            return np.concatenate(parts)
        result=least_squares(residual,start,bounds=(np.r_[np.log([20.,.01,.01,.1]),np.full(5,-.5)],
            np.r_[np.log([600.,100.,10.,30.]),np.full(5,.5)]),max_nfev=100,x_scale='jac',diff_step=1e-4)
        if not result.success:raise ValueError('Pouch fit did not converge')
        return result.x
    p=fit(False,np.r_[np.log([100.,1.,.3,2.]),np.zeros(5)]);p=fit(True,p)
    save(output/'frozen-candidate.json',dict(model_id=MODEL,parameters=p.tolist(),electrical=model,qualification='candidate',native_installed=False,
        geometry='Effective planar slab, no physical single-cell dimensions',source_plan=str(output/'plan.json'),
        scope='Warm unsealed discharges; conditional initial-equilibrium bath; no separately identified material k/Cv/h'))
    reports=[];status['cases']=[]
    for r in rows:
        out=simulate(p,r,model);fine=simulate(p,r,model,layers=48);a=r['trace'];e=out['shell_k']-273.15-a['temperature_c'];v=out['electrical']['voltage_v']-a['voltage']
        item=dict(id=r['id'],split=r['role'],shell_rmse_k=float(np.sqrt(np.mean(e*e))),shell_max_abs_k=float(max(abs(e))),
            voltage_rmse_v=float(np.sqrt(np.mean(v*v))),voltage_max_abs_v=float(max(abs(v))),core_max_c=float(max(out['core_k'])-273.15),
            thermal_max_residual_j=float(max(abs(out['residual_j']))),radial_doubling_max_k=float(max(abs(out['shell_k']-fine['shell_k']))),
            rc_residual_j=out['electrical']['rc_residual_j'],counter_error_ah=r['counter_error_ah'])
        reports.append(item);status['cases'].append(curve(r,out));save(output/'report.json',reports);save(output/'status.json',status)
        print(json.dumps(item),flush=True)
        for k in ('_operator','_network'):r.pop(k,None)
    status.update(status='all admissible unsealed warm pouch protocols evaluated');save(output/'status.json',status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('profile',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();run(a.profile,a.output)
