"""Samsung30T warm electrical refinement from HPPC and complete CSV CC steps.

Carry the v1 OCV/R seed. Original whole-file final roles are never opened.
Previously exposed CC development files are explicitly promoted to training;
remaining drive checks cannot select coefficients or RC time constants.
"""
import argparse
import copy
import json
from pathlib import Path
import re

import numpy as np
from scipy.optimize import lsq_linear

from .characterization import SOC, hats, filtered_current, load, first_counter_segment, evaluate
from .mcmaster_cc import read_csv_blocks
from .turnigy import initial_boundary
from .sources import save, digest
from .splits import Policy

MODEL='samsung-inr21700-30t'


def solve(rows, seed):
    n=len(SOC);best=None;history=[];base=np.asarray(seed['ocv_v'])
    prior=np.r_[np.zeros(n),seed['r0_ohm'],seed['r1_ohm']]
    penalty=np.zeros((2*(n-1),2*n+1))
    for j,w in enumerate((.3,1.)):
        penalty[j*(n-1):(j+1)*(n-1),j*n:(j+1)*n]=w*np.diff(np.eye(n),axis=0)
    for tau in (1.,3.,10.,30.,100.,300.):
        for r in rows:
            a=r['trace'];t=a['time'];i=a['current'];b=hats(1+a['ah']/seed['c20_discharge_capacity_ah'])
            state=filtered_current(t,i[:,None],tau,'right_hold')[:,0]
            state+=r['initial_current_a']*-np.expm1(-r['initial_elapsed_s']/tau)*np.exp(-(t-t[0])/tau)
            r['matrix']=np.c_[b,b*i[:,None],state];r['target']=a['voltage']-b@base
        def fit(full):
            matrices=[penalty,.001*np.eye(2*n+1)];targets=[np.zeros(len(penalty)),.001*prior]
            for r in rows:
                ids=r['selected'] if full else r['selected']&~r['check']
                w=np.sqrt(r['weight']/ids.sum())
                matrices.append(w*r['matrix'][ids]);targets.append(w*r['target'][ids])
            result=lsq_linear(np.vstack(matrices),np.concatenate(targets),
                bounds=(np.r_[np.full(n,-.1),np.full(n+1,1e-6)],np.r_[np.full(n,.1),np.full(n+1,1.)]),
                tol=1e-10,max_iter=200)
            if not result.success:raise ValueError('Joint fit did not converge')
            return result.x
        p=fit(False);score=0.
        for r in rows:
            mask=r['selected']&r['check']
            score+=r['weight']*np.mean((r['matrix'][mask]@p-r['target'][mask])**2)
        full=fit(True);monotonic=bool(np.all(np.diff(base+full[:n])>=0))
        entry=dict(tau_s=tau,fit_block_rmse_v=float(np.sqrt(score)),monotonic_ocv=monotonic)
        history.append(entry)
        if monotonic and (best is None or score<best[0]):best=(score,tau,full.copy())
    if best is None:raise ValueError('No monotonic candidate')
    _,tau,p=best;model=copy.deepcopy(seed)
    model.update(ocv_v=(base+p[:n]).tolist(),r0_ohm=p[n:2*n].tolist(),r1_ohm=float(p[-1]),
        tau_s=tau,polarization_capacitance_f=float(tau/p[-1]),current_interpolation='right_hold',selection=history)
    return model


def run(prior_path,output,audit_path,cc_weight=.5,solver=solve,evaluator=evaluate,extra_sources=(),groups=('25degC','40degC')):
    if cc_weight not in (0.,.5):raise ValueError('Declared ablation weights are0 or0.5')
    wrapper=json.loads(prior_path.read_text());prior=wrapper['parameters']
    if wrapper['model_id']!=MODEL:raise ValueError('Model-specific electrical fit')
    policy=Policy(Path(prior['split_policy']['path']),Path(prior['source']),MODEL)
    root=policy.source;manifest=json.loads((root/'source-manifest.json').read_text())
    files={r['path']:r for r in manifest['files']}
    promoted=[p for g in groups for p in sorted((root/'raw'/g).glob('*Dis_*.mat'))]
    for p in promoted:policy.allow_calibration_read(p)
    output.mkdir(parents=True,exist_ok=False)
    for name in ('samsung_joint.py','mcmaster_cc.py','turnigy.py','characterization.py','splits.py','sources.py')+tuple(extra_sources):
        (output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    save(output/'fit-policy.json',dict(model_id=MODEL,prior=str(prior_path),prior_sha256=digest(prior_path),
        input_audit=str(audit_path),input_audit_sha256=digest(audit_path),
        promoted_previously_exposed_development_files=[dict(path=str(p),sha256=digest(p)) for p in promoted] if cc_weight else [],
        declared_cc_checks=[dict(path=str(p),sha256=digest(p)) for p in promoted],cc_family_weight=cc_weight,
        solver=solver.__module__+'.'+solver.__name__,evaluator=evaluator.__module__+'.'+evaluator.__name__,
        fit='Seed HPPC plus declared CC family weight; zeroCC is the source-convention-only ablation',
        selection='Five interleaved300s blocks within training only; no drive or final outcomes used to select tau',
        final_validation_opened=False))
    status=dict(kind='electrical',model=MODEL,run=output.name,status='running',cases=[],
        stage='Warm HPPC + original CC steps; prior parameter seed retained',holdout='Final protocols are not opened by this fit',
        assessment='Previously exposed CC files now training; drive development checks frozen after fit')
    save(output/'status.json',status);candidate=copy.deepcopy(prior);report={};excluded=[]
    for group in groups:
        seed=prior['temperature_groups'][group];pulse=Path(seed['sources'][1]);policy.allow_calibration_read(pulse)
        a=first_counter_segment(load(pulse));a['current_interpolation']='right_hold'
        rows=[dict(id=pulse.name,trace=a,initial_current_a=0.,initial_elapsed_s=0.,weight=1-cc_weight)]
        for path in [p for p in promoted if p.parent.name==group]:
            csvpath=path.with_name(re.sub(r'_(?:n|-)?\d+degC_.*$','',path.stem.split(' ',1)[1])+'.csv')
            entry=files[str(csvpath.relative_to(root))]
            if digest(csvpath)!=entry['metadata']['content_details']['sha256_hash']:raise ValueError('CSV source hash changed')
            for raw,first in read_csv_blocks(csvpath):
                boundary=initial_boundary(first,raw['current'][0],raw['voltage'][0])
                raw['ah']=raw['ah']-raw['ah'][0]+boundary['charge_ah'];raw['current_interpolation']='right_hold'
                rows.append(dict(id=path.name+'#step'+raw['step'],trace=raw,
                    initial_current_a=boundary['current_a'],initial_elapsed_s=boundary['elapsed_cc_s']))
        for j,r in enumerate(rows):
            t=r['trace']['time'];i=r['trace']['current']
            r['selected']=np.ones(len(t),dtype=bool) if j else (np.r_[True,np.floor(t[1:]/2)!=np.floor(t[:-1]/2)]|np.r_[False,abs(np.diff(i))>.2])
            r['check']=(np.floor(t/300).astype(int)%5)==4
            if j:r['weight']=cc_weight/(len(rows)-1)
        model=solver(rows,seed);candidate['temperature_groups'][group]=model;report[group]={}
        save(output/'parameters.partial.json',candidate)
        checks=[(r['id'],r['trace'],'joint training' if r['weight'] else 'CC diagnostic (unfitted)',r['initial_current_a'],r['initial_elapsed_s']) for r in rows]
        for path in sorted((root/'raw'/group).glob('*.mat')):
            if policy.role(path)!='development_check' or path in promoted:continue
            if not any(k in path.name for k in ('UDDS','HWFET','US06','Mixed','Cap_1C')):continue
            policy.allow_calibration_read(path)
            try:a=first_counter_segment(load(path))
            except ValueError as error:
                excluded.append(dict(source=str(path),sha256=digest(path),reason=str(error)))
                save(output/'excluded.json',excluded)
                continue
            a['current_interpolation']='right_hold'
            checks.append((path.name,a,'frozen development check',0.,0.))
        for name,a,role,initial_i,elapsed in checks:
            if 'electrical_model' in model:
                metrics,v=evaluator(model,a,initial_i,elapsed)
            else:
                metrics,v=evaluator(model,a);v+=model['r1_ohm']*initial_i*-np.expm1(-elapsed/model['tau_s'])*np.exp(-(a['time']-a['time'][0])/model['tau_s'])
            e=v-a['voltage'];t=a['time'];metrics.update(voltage_rmse_v=float(np.sqrt(np.mean(e**2))),voltage_max_abs_v=float(abs(e).max()),
                voltage_bias_v=float(e.mean()),time_rmse_v=float(np.sqrt(np.trapz(e**2,t)/(t[-1]-t[0]))),split=role)
            report[group][name]=metrics
            ids=np.unique(np.linspace(0,len(t)-1,min(1800,len(t))).astype(int))
            status['cases'].append(dict(id=group+'/'+name,split=role,time_s=t[ids].tolist(),measured_voltage_v=a['voltage'][ids].tolist(),predicted_voltage_v=v[ids].tolist(),voltage_rmse_v=metrics['voltage_rmse_v']))
        status['stage']='Warm joint fit: '+group;save(output/'status.json',status);save(output/'report.json',report)
        print(group,'RC',model.get('rc_branches',model.get('r1_ohm_by_soc',model.get('tau_s'))),'developmentRMS mV',[round(r['voltage_rmse_v']*1000,1) for r in report[group].values() if r['split']=='frozen development check'],flush=True)
    candidate.update(retained_prior=str(prior_path),retained_prior_sha256=digest(prior_path),
        fit_policy=str(output/'fit-policy.json'),final_validation_opened=False,native_installed=False,
        cc_family_weight=cc_weight,
        qualification='candidate',changed_temperature_groups=list(groups),current_interpolation='right_hold',
        excluded=excluded,
        limits=['Warm25/40C fitted with source-specific right-held current and full declared CC step initialization.',
                'Cold groups retained from prior and remain unqualified; their original current convention is unchanged.',
                'SOC conditioned on publisher Ah; independent current-integrated validation pending.',
                'No geometry/thermal fixture, aging, native or temperature interpolation qualification.'])
    # The convention is group-local: retained cold groups still use linear.
    for group,m in candidate['temperature_groups'].items():
        if group not in groups:m.setdefault('current_interpolation','linear')
    save(output/'frozen-candidate.json',candidate)
    status['status']='warm joint candidate complete';save(output/'status.json',status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('prior','output','audit'):p.add_argument(name,type=Path)
    p.add_argument('--cc-weight',type=float,choices=[0.,.5],default=.5)
    a=p.parse_args();run(a.prior,a.output,a.audit,a.cc_weight)
