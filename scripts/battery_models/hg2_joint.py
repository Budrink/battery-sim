"""Shared warm HG2 electrical component across McMaster and KIT.

Only HPPC plus stable interior-SOC fit-cell KIT prefixes enter fitting. KIT's
rough SOC is not treated as a measured endpoint. Final validation stays sealed.
Thermal material/fixture parameters and reversible coefficient remain frozen.
"""
import argparse
import copy
import csv
import json
from pathlib import Path
import numpy as np
from scipy.optimize import lsq_linear
from scripts.hg2.thermal_source import load_windows
from .characterization import SOC, hats, filtered_current, first_counter_segment, load, evaluate
from .sources import save,digest
from .splits import Policy


def window_trace(c,model):
    return dict(time=c['time_s'],current=c['current_a'],voltage=c['voltage_v'],
                ah=model['c20_discharge_capacity_ah']*(c['soc_percent']/100-1),source_sha256=next(iter(c['inputs'].values())))


def charge_audit(c):
    path=next(Path(p).parent/'capacity.csv' for p in c['inputs'] if 'pulses.csv' in p)
    with path.open() as f:
        preceding=[r for r in csv.DictReader(f) if float(r['timestamp_s'])<=c['absolute_start_timestamp_s']]
    if not preceding:raise ValueError('Missing preceding measured capacity')
    q=float(preceding[-1]['capacity_ah']);t=c['time_s'];i=c['current_a'];soc=c['soc_percent']/100
    current_q=np.r_[0.,np.cumsum(np.diff(t)*(i[:-1]+i[1:])/7200)]
    closed_soc=soc[0]+current_q/q
    ds=np.diff(soc);mask=(abs(ds)>1e-4)&(abs(np.diff(i))<.01)&(soc[:-1]>.15)&(soc[:-1]<.85)
    inferred=np.diff(current_q)[mask]/ds[mask]
    return dict(initial_measured_capacity_ah=q,capacity_source=str(path),capacity_source_sha256=digest(path),
        capacity_timestamp_s=float(preceding[-1]['timestamp_s']),
        implied_source_soc_capacity_median_ah=float(np.median(inferred)),
        closed_soc_range=[float(closed_soc.min()),float(closed_soc.max())],
        closed_vs_publisher_soc_rmse=float(np.sqrt(np.mean((closed_soc-soc)**2))),
        initial_condition='Only initial publisher SOC; no later reset, clamp or fitted offset'),closed_soc


def run(output,kit_weight=.5):
    output.mkdir(parents=True,exist_ok=False)
    prior_path=Path('data/calibration/model-electrical-hg2-20261119-r4/frozen-candidate.json')
    selected_path=Path('examples/battery-models/lg-inr18650hg2-v1.json')
    prior=json.loads(prior_path.read_text());selected=json.loads(selected_path.read_text())
    (output/'source.py').write_text(Path(__file__).read_text())
    save(output/'status.json',dict(kind='electrical',run=output.name,model=prior['model_id'],status='running',
        stage='Joint KIT / McMaster warm electrical identification',cases=[],holdout='Final validation sealed'))
    policy=Policy(Path(prior['split_policy']['path']),Path(prior['source']),prior['model_id'])
    cases,_=load_windows(Path('data/calibration/hg2-thermal-windows-20261119-r7'))
    entropy=np.interp(SOC*100,selected['electrical_heat']['soc_percent'],selected['electrical_heat']['entropy_mv_per_k'])*.001
    groups=('25degC','40degC');n=len(SOC);cols=n+2*(n+1)
    seed_ocv=np.mean([np.array(prior['temperature_groups'][g]['ocv_v'])-entropy*(int(g[:-4])-25) for g in groups],axis=0)
    initial=np.concatenate([np.zeros(n)]+[np.r_[prior['temperature_groups'][g]['r0_ohm'],prior['temperature_groups'][g]['r1_ohm']] for g in groups])
    matrices=[];targets=[];training={};pulse_traces={}
    def matrix(trace,group):
        m=prior['temperature_groups'][group];soc=1+trace['ah']/m['c20_discharge_capacity_ah'];b=hats(soc)
        a=np.zeros((len(soc),cols));a[:,:n]=b
        offset=n+groups.index(group)*(n+1)
        a[:,offset:offset+n]=b*trace['current'][:,None]
        a[:,offset+n]=filtered_current(trace['time'],trace['current'][:,None],m['tau_s'])[:,0]
        base=b@(seed_ocv+entropy*(int(group[:-4])-25))
        return a,base
    for group in groups:
        m=prior['temperature_groups'][group];path=Path(m['sources'][1]);policy.allow_calibration_read(path)
        trace=first_counter_segment(load(path));pulse_traces[group]=trace
        a,base=matrix(trace,group);t=trace['time'];idx=np.flatnonzero(np.r_[True,np.floor(t[1:]/5)!=np.floor(t[:-1]/5)]|
           np.r_[False,abs(np.diff(trace['current']))>.2])
        w=np.sqrt((1-kit_weight)/len(idx));matrices.append(a[idx]*w);targets.append((trace['voltage'][idx]-base[idx])*w)
        subset=[c for c in cases if c['split']=='fit' and str(c['bath_target_c'])+'degC'==group]
        for c in subset:
            trace=window_trace(c,m);a,base=matrix(trace,group);t=trace['time'];soc=c['soc_percent']
            mask=(t>=3600)&(t<=18*3600)&(soc>=10)&(soc<=90)&(abs(np.gradient(trace['current'],t))<.002)
            if mask.sum()<100:raise ValueError('Insufficient stable interior-SOC training data')
            w=np.sqrt(kit_weight/(len(subset)*mask.sum()))
            matrices.append(a[mask]*w);targets.append((trace['voltage'][mask]-base[mask])*w)
            training[c['id']]=dict(rows=int(mask.sum()),first_s=3600,last_s=18*3600,soc_percent=[10,90])
    # Weak parameter prior carries the previous law forward. Smooth only its
    # corrections and R0, never change measured heat/bath to absorb voltage error.
    matrices.append(.02*np.eye(cols));targets.append(.02*initial)
    penalty=np.zeros((3*(n-1),cols));penalty[:n-1,:n]=.2*np.diff(np.eye(n),axis=0)
    for j in range(2):penalty[(j+1)*(n-1):(j+2)*(n-1),n+j*(n+1):n+j*(n+1)+n]=.2*np.diff(np.eye(n),axis=0)
    matrices.append(penalty);targets.append(np.zeros(len(penalty)))
    fit=lsq_linear(np.vstack(matrices),np.concatenate(targets),
        bounds=(np.r_[np.full(n,-.15),np.full(cols-n,1e-6)],np.r_[np.full(n,.15),np.full(cols-n,.5)]),tol=1e-10,max_iter=200)
    if not fit.success:raise ValueError('Joint electrical fit did not converge')
    profile=copy.deepcopy(prior)
    for j,group in enumerate(groups):
        m=profile['temperature_groups'][group];offset=n+j*(n+1)
        m.update(ocv_v=(seed_ocv+fit.x[:n]+entropy*(int(group[:-4])-25)).tolist(),
                 r0_ohm=fit.x[offset:offset+n].tolist(),r1_ohm=float(fit.x[offset+n]),
                 polarization_capacitance_f=float(m['tau_s']/fit.x[offset+n]))
        if np.min(np.diff(m['ocv_v']))<0:
            save(output/'rejected-candidate.json',profile)
            save(output/'status.json',dict(kind='electrical',run=output.name,status='rejected',
                stage='Nonmonotonic OCV candidate',cases=[]))
            raise ValueError('Nonmonotonic OCV candidate; failed parameters preserved')
    profile.update(retained_prior=str(prior_path),retained_prior_sha256=digest(prior_path),
        joint_fit=dict(kit_weight=kit_weight,kit_training=training,entropy_source=str(selected_path),
                       shared_ocv='U25(SOC) + frozen dU/dT * (nominal group temperature - 25 C)',
                       limits='KIT endpoint SOC is rough; all endpoint scores still reported. Cold groups unchanged/unqualified'),
        qualification='candidate',native_installed=False,final_validation_opened=False)
    profile['limits']=[
        'Warm groups jointly use one McMaster cell and multiple KIT cells; cold groups retain the prior single-cell fit',
        'KIT training uses rough publisher SOC only at stable 10-90% interior points; endpoint errors remain reported',
        'C/20 capacity and publisher Ah define McMaster SOC; closed SOC/aging feedback remains unqualified',
        'No thermal geometry or fixture coefficient transferred between sources',
        'Fixed-capacitance RC per nominal temperature group; continuous temperature feedback not yet installed']
    save(output/'frozen-candidate.json',profile);(output/'source.py').write_text(Path(__file__).read_text())
    reports={};curves=[];audit={}
    def score(label,trace,group,role):
        m=profile['temperature_groups'][group];new,pred=evaluate(m,trace);old,_=evaluate(prior['temperature_groups'][group],trace)
        reports[label]=dict(role=role,baseline_rmse_v=old['voltage_rmse_v'],candidate_rmse_v=new['voltage_rmse_v'])
        ids=np.unique(np.r_[np.arange(0,len(pred),max(1,len(pred)//1600)),len(pred)-1])
        curves.append(dict(id=label,split=role,time_s=trace['time'][ids].tolist(),measured_voltage_v=trace['voltage'][ids].tolist(),
            predicted_voltage_v=pred[ids].tolist(),voltage_rmse_v=new['voltage_rmse_v']))
    for c in cases:
        group=str(c['bath_target_c'])+'degC';m=profile['temperature_groups'][group]
        trace=window_trace(c,m);score('KIT/'+c['id'],trace,group,'previously viewed; '+c['split'])
        audit[c['id']],soc=charge_audit(c)
        closed=dict(trace,ah=m['c20_discharge_capacity_ah']*(soc-1))
        audit[c['id']]['closed_soc_voltage_rmse_v']=evaluate(m,closed)[0]['voltage_rmse_v']
    baseline_reports=json.loads((prior_path.parent/'report.json').read_text())
    for group in groups:
        for name in baseline_reports[group]:
            path=Path(prior['source'])/'raw'/group/name
            policy.allow_calibration_read(path)
            score('McMaster/'+group+'/'+name,first_counter_segment(load(path)),group,
                  'fit HPPC' if 'HPPC' in name else 'development protocol')
    save(output/'charge-audit.json',audit);save(output/'report.json',reports)
    save(output/'status.json',dict(kind='electrical',run=output.name,model=prior['model_id'],status='joint warm fit complete',
        stage='Shared HG2 electrical response; physical thermal coefficients unchanged',
        holdout='44 final McMaster protocols remain sealed',cases=curves,
        assessment='KIT interior SOC training only; full endpoint errors shown; charge-state audit separate'))
    print(json.dumps({k:v for k,v in reports.items() if k.startswith('KIT/')},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--kit-weight',type=float,default=.5)
    a=p.parse_args()
    if not 0<a.kit_weight<1:raise ValueError('Both source families must participate')
    run(a.output,a.kit_weight)
