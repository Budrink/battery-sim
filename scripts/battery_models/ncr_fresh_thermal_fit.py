"""Fit the electrical temperature response to initial five-temperature tests.

Common OCV and geometry are inherited. Each cell has one fresh chemical stock
and one reference transport/resistance pair across temperatures. Second repeats
remain excluded from identification.
"""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.optimize import least_squares

from .charge_diffusion import initial_occupancy
from .ncr_diffusion_data import load
from .ncr_diffusion_fit import residual
from .ncr_aging_split import training_allowed
from .ncr_frozen_campaign import POLICY
from .thermal_charge_diffusion import Circuit, voltage
from .bounded_difference import jacobian
from .sources import save,digest


def fit(audit, output, max_nfev=150, three_volume=False, seed=None):
    output.mkdir(parents=True,exist_ok=False)
    plan=json.loads((audit/'plan.json').read_text())
    common=json.loads(Path(plan['common']).read_text())
    if digest(Path(plan['common']))!=plan['common_sha256']:raise ValueError('Common circuit changed')
    legacy=Path(plan['legacy_fit_plan']) if plan.get('legacy_fit_plan') else None
    roles={r['physical_cell']:r['role'] for r in json.loads(POLICY.read_text())['files']}
    cells=plan['cells'];data=[];initial=[]
    audited=json.loads((audit/'report.json').read_text())
    for c in cells:
        if not training_allowed(c,roles[c],legacy):raise ValueError('Excluded training cell')
        refusals=[]
        rows=load(c,metadata_path=audit/(c+'-initial-index.json'),repeats=(0,),boundary_refusals=refusals,temperature_history=True)
        if refusals or len(rows)!=5:raise ValueError('Five complete initial first repeats required')
        for row in rows:
            row['initial_soc']=initial_occupancy(row['initial_v'],common['ocv_parameters'])
            if not np.isfinite(row['full_temperature']).all() or min(row['full_temperature'])<=-273.15:
                raise ValueError('Measured temperature history unavailable')
        reference=next(r for r in audited if r['cell']==c and r['label']=='RTP25')
        ch=reference['characterization'];x=298.15/(reference['temperature_c']+273.15)-1
        initial.extend([ch['nuisance_Q_ah'],np.log(ch['tau_s'])-27*x,np.log(ch['r_ohm'])-4*x])
        data.extend(rows)
    circuit=Circuit(output/'kernel')
    source=output/'source';source.mkdir()
    for name in ('ncr_fresh_thermal_fit.py','thermal_charge_diffusion.py','thermal_charge_diffusion.cpp','ncr_diffusion_data.py','bounded_difference.py'):
        shutil.copyfile(Path(__file__).with_name(name),source/name)
    save(output/'plan.json',dict(audit=str(audit),audit_plan_sha256=digest(audit/'plan.json'),
        cells=cells,common=common,first_repeats_only=True,final_opened=False,three_volume=three_volume,seed=str(seed) if seed else None,
        law='Measured instantaneous T(t), charge-conserving two-volume circuit; Arrhenius tau/R; one fresh Q per cell across all five temperatures'))
    lower=np.tile([3.0,np.log(.1),np.log(.005)],len(cells)).tolist()+[0.,0.]
    upper=np.tile([3.6,np.log(1000),np.log(.5)],len(cells)).tolist()+[80.,30.]
    for i,c in enumerate(cells):
        qmin=max(-np.min(np.r_[0.,np.cumsum(np.diff(r['full_time'])*(r['full_current'][:-1]+r['full_current'][1:]))/7200])/r['initial_soc'] for r in data if r['cell']==c)
        lower[3*i]=qmin+1e-4
        initial[3*i]=max(initial[3*i],qmin+.01)
    start=np.r_[initial,27.,4.] if seed is None else np.asarray(json.loads(seed.read_text())['parameters'])
    thermal_index=3*len(cells)
    if three_volume:
        if len(start)==thermal_index+2:start=np.r_[start,np.log(10.),.2]
        lower.extend([0.,.001]);upper.extend([np.log(1e4),.95])
    calls=0;best=np.inf

    def predict(p,row):
        i=cells.index(row['cell']);q,log_tau,log_r=p[3*i:3*i+3]
        method=circuit.three_volume if three_volume else circuit.trajectory
        extra=dict(slow_ratio=np.exp(p[thermal_index+2]),deep_fraction=p[thermal_index+3]) if three_volume else {}
        full=method(row['full_time'],row['full_current'],row['full_temperature'],
            capacity=q,fraction=common['surface_fraction'],tau_25=np.exp(log_tau),
            theta_tau=p[thermal_index],fast_r=common['fast_r_ohm'],initial_soc=row['initial_soc'],**extra)
        selected={k:v[row['selected']] for k,v in full.items() if k!='fractions'}
        volts=voltage(selected,row['full_current'][row['selected']],row['full_temperature'][row['selected']],
            common['ocv_parameters'],np.exp(log_r),p[thermal_index+1],optimizer_extension=True)
        violation=np.array([min(0.,min(full['surface'])),max(0.,max(full['surface'])-1),
                            min(0.,min(full['bulk'])),max(0.,max(full['bulk'])-1)])
        if three_volume:violation=np.r_[violation,min(0.,min(full['deep'])),max(0.,max(full['deep'])-1)]
        return volts,violation,full

    def objective(p):
        nonlocal calls,best
        parts=[]
        for row in data:
            volts,violation,_=predict(p,row)
            parts.extend(residual(row,volts,violation))
        calls+=1;cost=float(np.linalg.norm(parts))
        if cost<best:
            best=cost;save(output/'best.json',dict(parameters=p.tolist(),score=cost,calls=calls))
        if calls%25==1:print(calls,cost,flush=True)
        return parts
    result=least_squares(objective,start,jac=jacobian(objective,lower,upper),bounds=(lower,upper),
        max_nfev=max_nfev,x_scale='jac',ftol=1e-6,xtol=1e-7,gtol=1e-7)
    p=result.x
    frozen=dict(common=common,theta_tau=float(p[thermal_index]),theta_r=float(p[thermal_index+1]),
                slow_ratio=float(np.exp(p[thermal_index+2])) if three_volume else None,deep_fraction=float(p[thermal_index+3]) if three_volume else None,
                cells={c:dict(capacity_ah=float(p[3*i]),tau_25_s=float(np.exp(p[3*i+1])),r_25_ohm=float(np.exp(p[3*i+2]))) for i,c in enumerate(cells)},
                parameters=p.tolist(),success=bool(result.success),nfev=result.nfev,message=result.message,
                scope='Fresh thermal electrical candidate; not an aging-law update')
    save(output/'frozen-candidate.json',frozen)
    reports=[]
    for row in data:
        volts,violation,state=predict(p,row);error=volts-row['voltage']
        fractions=state.get('fractions',[common['surface_fraction'],1-common['surface_fraction']])
        partition=fractions[0]*state['surface']+fractions[1]*state['bulk']
        if three_volume:partition+=fractions[2]*state['deep']
        report=dict(cell=row['cell'],test=row['test'],repeat=0,
            loaded_rmse_v=float(np.sqrt(np.mean(error[row['loaded']]**2))),
            rest_rmse_v=float(np.sqrt(np.mean(error[row['rest']]**2))),
            max_domain_violation=float(max(abs(violation))),
            charge_partition_residual=float(max(abs(partition-state['mean']))))
        reports.append(report)
    save(output/'report.json',reports)
    print(frozen,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audit',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--max-nfev',type=int,default=150)
    parser.add_argument('--three-volume',action='store_true');parser.add_argument('--seed',type=Path)
    args=parser.parse_args();fit(args.audit,args.output,args.max_nfev,args.three_volume,args.seed)
