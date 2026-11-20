"""E66 retained-seed HPPC/GITT fit; whole final discharges remain excluded.

Fixed positive RC capacitances describe fast and slow relaxation. Each group
is separate; no continuous-temperature or native/module qualification implied.
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np

from .characterization import evaluate as single_evaluate
from .e66 import MODEL,read,unique
from .multi_rc import solve,evaluate,TAU_CHOICES
from .sources import save,digest
from .splits import Policy

CHOICES=TAU_CHOICES+[(30.,1000.),(100.,3000.)]


def run(prior_path,output,cc_training=False):
    wrapper=json.loads(prior_path.read_text());prior=wrapper['parameters']
    if wrapper['model_id']!=MODEL:raise ValueError('E66 prior required')
    source=Path('data/experiments/lg-e66-mcmaster-v1')
    policy=Policy(Path(prior['split_policy']['path']),source,MODEL)
    output.mkdir(parents=True,exist_ok=False)
    save(output/'fit-policy.json',dict(prior=str(prior_path),prior_sha256=digest(prior_path),
        fit='Equal family weights HPPC/GITT'+('/0.5C' if cc_training else '')+' at10/25C; prior OCV/R retained',
        selection='Every fifth300s block within training; full input history retained',
        tau_choices_s=[list(x) for x in CHOICES],checks='C/3 only' if cc_training else 'Declared0.5C and C/3 only; no final1C or final drives',
        final_validation_opened=False,native_installed=False))
    for name in ('e66_relaxation.py','e66.py','multi_rc.py','characterization.py','polarization.py','sources.py','splits.py'):
        (output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    status=dict(kind='electrical',model=MODEL,run=output.name,status='running',cases=[],
        stage='HPPC + GITT relaxation; unchanged prior parameter seed',
        holdout='Final outcomes excluded from fit and development scoring',assessment='Conditional source-Ah development; not independent validation')
    save(output/'status.json',status);candidate=copy.deepcopy(prior);report={};source_audit=[]
    for group in ('10degC','25degC'):
        folder=source/'extracted/Cell Data/Characterization'/group
        seed=prior['temperature_groups'][group];rows=[]
        train_suffixes=('_HPPC.mat','_GITT.mat')+(('_Dis_0p5C.mat',) if cc_training else ())
        for suffix in train_suffixes:
            path=unique(folder.rglob('*'+suffix));trace=read(path,policy);t=trace['time'];i=trace['current']
            mask=np.r_[True,np.floor(t[1:]/5)!=np.floor(t[:-1]/5)]|np.r_[False,abs(np.diff(i))>1.]
            rows.append(dict(id=path.name,trace=trace,selected=mask,check=(np.floor(t/300).astype(int)%5)==4,
                weight=1/len(train_suffixes),initial_current_a=0.,initial_elapsed_s=0.))
            source_audit.append(dict(path=str(path),sha256=digest(path),group=group,
                original_rows=trace['original_rows'],finite_prefix_rows=trace['finite_prefix_rows'],
                counter_reset_cut_time_s=trace['counter_reset_cut_time_s'],used_rows=len(t),
                initial_ah=trace['counter_initial_ah'],initial_current_a=float(i[0]),max_dt_s=float(np.diff(t).max())))
        save(output/'source-audit.json',source_audit)
        model=solve(rows,seed,CHOICES);candidate['temperature_groups'][group]=model;report[group]={}
        checks=[(r['id'],r['trace'],'training HPPC/GITT'+('/0.5C' if cc_training else '')) for r in rows]
        for suffix in (('_Cap_C_3.mat',) if cc_training else ('_Dis_0p5C.mat','_Cap_C_3.mat')):
            for path in sorted(folder.rglob('*'+suffix)):
                checks.append((path.name,read(path,policy),'development; not used for coefficients'))
        for name,trace,role in checks:
            old,_=single_evaluate(seed,trace);metrics,predicted=evaluate(model,trace)
            metrics.update(role=role,baseline_rmse_v=old['voltage_rmse_v'],
                original_rows=trace['original_rows'],used_rows=len(trace['time']),nonfinite_suffix_rows_excluded=trace['nonfinite_suffix_rows_excluded'],
                counter_reset_cut_time_s=trace['counter_reset_cut_time_s'],
                time_rmse_v=float(np.sqrt(np.trapz((predicted-trace['voltage'])**2,trace['time'])/(trace['time'][-1]-trace['time'][0]))))
            report[group][name]=metrics
            ids=np.unique(np.linspace(0,len(predicted)-1,min(1800,len(predicted))).astype(int))
            status['cases'].append(dict(id=group+'/'+name,split=role,time_s=trace['time'][ids].tolist(),
                measured_voltage_v=trace['voltage'][ids].tolist(),predicted_voltage_v=predicted[ids].tolist(),voltage_rmse_v=metrics['voltage_rmse_v']))
        save(output/'report.json',report);save(output/'parameters.partial.json',candidate)
        status['stage']='E66 relaxation candidate: '+group;save(output/'status.json',status)
        print(group,model['rc_branches'],[(k,round(v['baseline_rmse_v']*1000,2),round(v['voltage_rmse_v']*1000,2)) for k,v in report[group].items()],flush=True)
    candidate.update(retained_prior=str(prior_path),retained_prior_sha256=digest(prior_path),source=str(source),
        qualification='candidate',native_installed=False,final_validation_opened=False,
        changed_temperature_groups=['10degC','25degC'],fit_policy=str(output/'fit-policy.json'))
    candidate['limits']+=['HPPC/GITT first continuous counter prefix; source initial SOC and zero RC remain assumptions.',
                         'Fixed positive RC branches only; no common capacitance across temperature qualification.',
                         'Previously opened1C final results not used to fit/score this new candidate; no new independent validation.']
    save(output/'frozen-candidate.json',candidate)
    status.update(status='relaxation candidate complete',stage='HPPC/GITT fit and declared development checks complete')
    save(output/'status.json',status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('prior',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--cc-training',action='store_true')
    a=p.parse_args();run(a.prior,a.output,a.cc_training)
