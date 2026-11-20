"""Panasonic NCR18650PF characterization with explicit missing HPPC history.

Each continuous pulse block has a fitted initial RC voltage. No zero-current
bridge is invented across missing discharge segments. This identifies a
conditional electrical component, not a continuous thermal/aging replay.
"""
import argparse
from pathlib import Path
import json
import numpy as np
from scipy.optimize import lsq_linear
from .characterization import SOC, load, hats, filtered_current, capacity_ocv, first_counter_segment, evaluate
from .sources import digest, save
from .splits import Policy

MODEL = 'panasonic-ncr18650pf'


def blocks(trace, max_gap_s=120.):
    edges = np.r_[0, np.flatnonzero(np.diff(trace['time']) > max_gap_s)+1, len(trace['time'])]
    return [slice(int(a), int(b)) for a,b in zip(edges[:-1],edges[1:])]


def design(trace, capacity, tau):
    sections = blocks(trace)
    soc = 1 + trace['ah']/capacity
    shape = hats(soc)
    rc = np.zeros(len(soc))
    initial = np.zeros((len(soc),len(sections)))
    for j, section in enumerate(sections):
        t = trace['time'][section]
        rc[section] = filtered_current(t,trace['current'][section,None],tau,trace.get('current_interpolation','linear'))[:,0]
        initial[section,j] = np.exp(-(t-t[0])/tau)
    return np.c_[shape,trace['current'][:,None]*shape,rc,initial], sections


def fit(trace, capacity, ocv, seed=None):
    n=len(SOC); choice=None; history=[]
    # Select from the observed input timeline only; never interpolate over gaps.
    t=trace['time']; selected=np.r_[True,np.floor(t[1:]/2)!=np.floor(t[:-1]/2)]
    selected |= np.r_[False,abs(np.diff(trace['current']))>.2]
    index=np.flatnonzero(selected)
    train=index[(np.floor(t[index]/300).astype(int)%5)!=4]
    check=index[(np.floor(t[index]/300).astype(int)%5)==4]
    for tau in (1.,3.,10.,30.,100.,300.):
        matrix,sections=design(trace,capacity,tau)
        target=trace['voltage']-matrix[:,:n]@ocv
        penalty=np.zeros((2*(n-1),matrix.shape[1]))
        for j,weight in enumerate((.3,1.)):
            penalty[j*(n-1):(j+1)*(n-1),j*n:(j+1)*n]=weight*np.diff(np.eye(n),axis=0)
        bounds=(np.r_[np.full(n,-.15),np.full(n+1,1e-6),np.full(len(sections),-.5)],
                np.r_[np.full(n,.15),np.full(n+1,1.),np.full(len(sections),.5)])
        def solve(ids):
            a=np.vstack([matrix[ids]/np.sqrt(len(ids)),penalty])
            b=np.r_[target[ids]/np.sqrt(len(ids)),np.zeros(len(penalty))]
            if seed is not None:
                prior=np.r_[np.zeros(n),seed['r0_ohm'],seed['r1_ohm'],seed['initial_rc_voltage_v_by_block']]
                if len(prior)!=matrix.shape[1]:raise ValueError('Seed HPPC block scope changed')
                a=np.vstack([a,.001*np.eye(len(prior))]);b=np.r_[b,.001*prior]
            result=lsq_linear(a,b,bounds=bounds,tol=1e-9,max_iter=200)
            if not result.success:raise ValueError('PF conditional RC fit failed')
            return result.x
        p=solve(train)
        score=float(np.sqrt(np.mean((matrix[check]@p-target[check])**2)))
        history.append(dict(tau_s=tau,missing_fit_blocks_rmse_v=score))
        if choice is None or score<choice[0]:
            # Freeze arrays; Python loop closure must not leak the next tau.
            full=solve(index)
            choice=(score,tau,full,matrix,sections)
    _,tau,p,matrix,sections=choice
    model=dict(tau_s=tau,soc=SOC.tolist(),ocv_v=(ocv+p[:n]).tolist(),r0_ohm=p[n:2*n].tolist(),
               r1_ohm=float(p[2*n]),polarization_capacitance_f=float(tau/p[2*n]),
               c20_discharge_capacity_ah=capacity,selection=history,
               initial_rc_voltage_v_by_block=p[2*n+1:].tolist(),
               block_time_bounds_s=[[float(t[s.start]),float(t[s.stop-1])] for s in sections],
               current_interpolation=trace.get('current_interpolation','linear'),
               initial_state_scope='Each gap has unknown intervening current; initial RC states fitted only to HPPC')
    prediction=matrix@p+matrix[:,:n]@ocv
    return model,prediction


def run(source,split,output,prior_path=None,input_audit=None,groups=('25degC','10degC')):
    policy=Policy(split,source,MODEL)
    output.mkdir(parents=True,exist_ok=False)
    (output/'source.py').write_text(Path(__file__).read_text())
    prior=None
    if prior_path is not None:
        wrapper=json.loads(prior_path.read_text());prior=wrapper['parameters']
        if wrapper['model_id']!=MODEL or input_audit is None:raise ValueError('Compatible prior and source-input audit required')
        save(output/'fit-policy.json',dict(prior=str(prior_path),prior_sha256=digest(prior_path),
            input_audit=str(input_audit),input_audit_sha256=digest(input_audit),
            changed_groups=list(groups),current_interpolation='right_hold',final_validation_opened=False))
        for name in ('characterization.py','splits.py','sources.py'):
            (output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    source_files=[source/key for key,row in policy.rows.items() if row['role']=='fit']
    slow=[p for p in source_files if 'C20 OCV Test_C20' in p.name]
    if len(slow)!=1:raise ValueError('Exactly one documented PF C20 reference required')
    policy.allow_calibration_read(slow[0])
    capacity,ocv=capacity_ocv(first_counter_segment(load(slow[0])),2.9)
    models=json.loads(json.dumps(prior['temperature_groups'])) if prior else {}
    reports={};curves=[];excluded=[]
    status=dict(kind='electrical',model=MODEL,run=output.name,status='running',cases=[],
        stage='PF: conditional pulse blocks with missing-current gaps',
        assessment='C20 + HPPC electrical fit; age/thermal coupling unresolved',
        holdout=f"{policy.document['counts']['final_validation']} whole experiments sealed")
    save(output/'status.json',status)
    for pulse in sorted(p for p in source_files if 'HPPC' in p.name):
        group=pulse.parent.parent.name
        if prior and group not in groups:continue
        policy.allow_calibration_read(pulse)
        trace=load(pulse)
        # Unlike the continuous loader: preserve every source Ah and every block.
        if abs(trace['ah'][0])>.001:raise ValueError('PF HPPC must begin at documented zero counter')
        seed=prior['temperature_groups'][group] if prior else None
        if seed:
            trace['current_interpolation']='right_hold'
            capacity=seed['c20_discharge_capacity_ah'];ocv=np.asarray(seed['ocv_v'])
        model,predicted=fit(trace,capacity,ocv,seed)
        model.update(source=str(pulse),source_sha256=digest(pulse))
        models[group]=model
        err=predicted-trace['voltage']
        reports[group]=dict(hppc=dict(voltage_rmse_v=float(np.sqrt(np.mean(err**2))),
            max_error_v=float(np.max(abs(err))),blocks=len(blocks(trace)),
            missing_gap_s=float(sum(trace['time'][b.start]-trace['time'][a.stop-1]
                              for a,b in zip(blocks(trace)[:-1],blocks(trace)[1:])))),development={})
        def curve(path,trace,predicted,split_label,rmse):
            ids=np.unique(np.r_[np.arange(0,len(predicted),max(1,len(predicted)//1800)),len(predicted)-1])
            curves.append(dict(id=group+'/'+path.stem,split=split_label,time_s=trace['time'][ids].tolist(),
                measured_voltage_v=trace['voltage'][ids].tolist(),predicted_voltage_v=predicted[ids].tolist(),voltage_rmse_v=rmse))
        curve(pulse,trace,predicted,'fit: conditional initial RC states',reports[group]['hppc']['voltage_rmse_v'])
        for path in sorted(pulse.parent.parent.rglob('*.mat')):
            if not any(k in path.name for k in ('US06','UDDS','HWFET','Cycle')):continue
            if policy.role(path)=='final_validation':continue
            policy.allow_calibration_read(path)
            try:
                test=first_counter_segment(load(path))
                if len(test['time'])<30:raise ValueError('Insufficient continuous samples')
                if len(blocks(test))>1:raise ValueError('Missing drive history; no continuous replay claimed')
                test['current_interpolation']=model['current_interpolation']
                metrics,predicted=evaluate(model,test)
            except ValueError as error:
                excluded.append(dict(source=str(path),reason=str(error)));continue
            metrics['split']='development_protocol_check'
            reports[group]['development'][path.name]=metrics
            curve(path,test,predicted,metrics['split'],metrics['voltage_rmse_v'])
        save(output/'report.json',reports)
        status.update(cases=curves,stage='PF electrical: '+group)
        save(output/'status.json',status)
        print(group,json.dumps(reports[group]['hppc']),'development',len(reports[group]['development']),flush=True)
    save(output/'excluded.json',excluded)
    profile=dict(model_id=MODEL,source=str(source),nominal_capacity_ah=2.9,temperature_groups=models,
        qualification='candidate',native_installed=False,final_validation_opened=False,
        c20_reference=dict(path=str(slow[0]),sha256=digest(slow[0]),capacity_ah=capacity),
        split_policy=dict(path=str(split),sha256=digest(split),counts=policy.document['counts']),
        source_manifest_sha256=digest(source/'source-manifest.json'),
        limits=['Different dates share one cell with documented aging; no age-independent fresh cold model claimed',
                'C20 measured May 8, after March warm HPPC; source chronology retained',
                'Source Ah defines conditional SOC; not a closed coulomb-counting prediction',
                'No current/heat interpolation across missing HPPC intervals',
                'Initial RC states per HPPC block are fitted nuisance conditions, not reusable material parameters',
                'Development drive cycles start at assumed rested zero polarization; not independent-cell validation'])
    if prior:
        profile.update(retained_prior=str(prior_path),retained_prior_sha256=digest(prior_path),
                       changed_temperature_groups=list(groups),input_audit=str(input_audit))
    save(output/'frozen-candidate.json',profile)
    status.update(status='conditional electrical first-pass complete',assessment='Gaps preserved; age/cold/thermal qualification pending')
    save(output/'status.json',status)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path);parser.add_argument('split',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--prior',type=Path);parser.add_argument('--input-audit',type=Path)
    parser.add_argument('--groups',nargs='+',default=['25degC','10degC'])
    args=parser.parse_args();run(args.source,args.split,args.output,args.prior,args.input_audit,args.groups)
