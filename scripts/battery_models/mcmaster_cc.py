"""Whole original CSV constant-current development checks for HG2 and30T.

Some publisher MAT files omit an initial minute or a much longer prefix. Use
the original single-step CSV clock, verify the duplicate source, and initialize
only the unlogged interval before its first row. Parameters are never fitted.
"""
import argparse
import csv
import json
from itertools import groupby
from pathlib import Path
import re

import numpy as np

from .characterization import evaluate, load, first_counter_segment
from .splits import Policy
from .sources import save, digest
from .turnigy import elapsed_seconds, initial_boundary

MODELS = {'lg-inr18650hg2', 'samsung-inr21700-30t'}


def read_csv_blocks(path):
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            if line.startswith('Time Stamp,'):
                header = next(csv.reader([line])); next(stream)
                rows = [dict(zip(header,r)) for r in csv.reader(stream) if r and r[0]]
                break
        else:
            raise ValueError('Original CSV header missing')
    phase_counts = {}
    for row in rows:
        phase_counts[row['Status']] = phase_counts.get(row['Status'],0)+1
    blocks = []; last_charge = None
    for (procedure,step,status), grouped in groupby(rows,lambda r:(r['Procedure'],r['Step'],r['Status'])):
        section = list(grouped)
        if status == 'CHA':last_charge = section[-1]
        if status != 'DCH':continue
        raw = parse_step(section,path)
        raw.update(csv_original_rows=len(rows),source_phase_rows=phase_counts,step=step,
                   procedure=procedure,preceding_charge_last_row=last_charge)
        blocks.append((raw,section[0]))
    if not blocks:raise ValueError('No declared discharge steps')
    return blocks


def parse_step(rows,path):
    fields = {'voltage':'Voltage','current':'Current','ah':'Capacity','temperature_c':'Temperature'}
    raw = {key:np.array([float(r[name]) for r in rows]) for key,name in fields.items()}
    raw['time'] = np.array([elapsed_seconds(r['Step Time']) for r in rows])
    raw['program_time_s'] = np.array([elapsed_seconds(r['Prog Time']) for r in rows])
    if not all(np.isfinite(x).all() for x in raw.values()) or np.any(np.diff(raw['time'])<0):
        raise ValueError('Invalid original source values/clock')
    if not np.allclose(raw['time']-raw['time'][0],raw['program_time_s']-raw['program_time_s'][0],atol=.002,rtol=0):
        raise ValueError('Step and program clocks disagree')
    keep = np.r_[True,np.array([rows[k]!=rows[k-1] for k in range(1,len(rows))])]
    raw = {k:v[keep] for k,v in raw.items()}
    raw.update(duplicate_rows_removed=int((~keep).sum()),source=str(path),source_sha256=digest(path))
    return raw


def score(model,profile,raw,first,old):
    boundary=initial_boundary(first,raw['current'][0],raw['voltage'][0])
    trace={k:(v.copy() if isinstance(v,np.ndarray) else v) for k,v in raw.items()}
    trace['ah']=raw['ah']-raw['ah'][0]+boundary['charge_ah']
    trace['current_interpolation']=model.get('current_interpolation',profile.get('current_interpolation','linear'))
    metrics,voltage=evaluate(model,trace)
    initial_rc=model['r1_ohm']*boundary['current_a']*-np.expm1(-boundary['elapsed_cc_s']/model['tau_s'])
    voltage+=initial_rc*np.exp(-(trace['time']-trace['time'][0])/model['tau_s'])
    error=voltage-trace['voltage'];t=trace['time']
    old['current_interpolation']=trace['current_interpolation'];old_metrics,_=evaluate(model,old)
    matches=np.flatnonzero((abs(raw['voltage']-old['voltage'][0])<1e-4)&(abs(raw['current']-old['current'][0])<1e-4))
    starts=[int(j) for j in matches if j+3<=len(t) and np.allclose(t[j:j+3]-t[j],old['time'][:3]-old['time'][0],atol=.002,rtol=0)
            and np.allclose(raw['voltage'][j:j+3],old['voltage'][:3],atol=1e-4,rtol=0)
            and np.allclose(raw['current'][j:j+3],old['current'][:3],atol=1e-4,rtol=0)]
    metrics.update(voltage_rmse_v=float(np.sqrt(np.mean(error**2))),voltage_max_abs_v=float(abs(error).max()),
        voltage_bias_v=float(error.mean()),time_rmse_v=float(np.sqrt(np.trapz(error**2,t)/(t[-1]-t[0]))),
        initial_boundary=boundary,initial_rc_v=float(initial_rc),observed_current_a=[float(trace['current'].min()),float(trace['current'].max())],
        csv_rows=len(t),mat_rows=len(old['time']),mat_first_matching_csv_rows=starts,
        csv_original_rows=raw['csv_original_rows'],source_phase_rows=raw['source_phase_rows'],
        step=raw['step'],preceding_charge_last_row=raw['preceding_charge_last_row'],
        mat_first_elapsed_step_s=[float(t[j]) for j in starts],old_mat_metrics=old_metrics if starts else None,
        clock='Original CSV Step Time; every declared DCH block separately. No measured-target selection.')
    return metrics,trace,voltage


def run(profile_path, output):
    wrapper = json.loads(profile_path.read_text()); profile = wrapper.get('parameters',wrapper)
    if wrapper['model_id'] not in MODELS:
        raise ValueError('Unqualified source model')
    root = Path(profile['source']); policy = Policy(Path(profile['split_policy']['path']),root,wrapper['model_id'])
    manifest = json.loads((root/'source-manifest.json').read_text())
    entries = {r['path']:r for r in manifest['files']}
    output.mkdir(parents=True,exist_ok=False)
    for name in ('mcmaster_cc.py','turnigy.py','characterization.py','splits.py','sources.py'):
        (output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    save(output/'source.json',dict(profile=str(profile_path),profile_sha256=digest(profile_path),
        parameters_refitted=False,final_validation_opened=False,
        scope='Development declared DCH step only, all its original CSV rows; subsequent recharge/pause phases counted separately. No target selection or shift.',
        initialization='Full charge before declared DCH; first-current constant prehistory over initial StepTime, then actual recorded current/counter. No voltage-derived SOC.'))
    status=dict(kind='electrical',model=wrapper['model_id'],run=output.name,status='running',cases=[],
        stage='Frozen parameters; complete declared CC step from original CSV',holdout='Final experiments remain sealed',
        assessment='No refit. Original elapsed step clock; declared CC prehistory. Measured source Ah conditions SOC.')
    save(output/'status.json',status);results={}
    for group,model in profile['temperature_groups'].items():
        folder=root/'raw'/group;results[group]={}
        for path in sorted(folder.glob('*Dis_*.mat')):
            if policy.role(path)=='final_validation':continue
            policy.allow_calibration_read(path)
            csvname=re.sub(r'_(?:n|-)?\d+degC_.*$', '', path.stem.split(' ',1)[1])+'.csv'
            csvpath=path.with_name(csvname);entry=entries[str(csvpath.relative_to(root))]
            if digest(csvpath)!=entry['metadata']['content_details']['sha256_hash']:
                raise ValueError('Original CSV differs from publisher checksum')
            old=first_counter_segment(load(path))
            for raw,first in read_csv_blocks(csvpath):
                metrics,trace,voltage=score(model,profile,raw,first,old);t=trace['time']
                key=path.name+'#step'+raw['step'];results[group][key]=metrics
                np.savez_compressed(output/(path.stem+'-step'+raw['step']+'.npz'),time_s=t,current_a=trace['current'],source_ah=raw['ah'],used_ah=trace['ah'],
                    source_program_time_s=raw['program_time_s'],measured_voltage_v=trace['voltage'],predicted_voltage_v=voltage)
                status['cases'].append(dict(id=group+'/'+key,split='Complete declared DCH step; frozen development',time_s=t.tolist(),
                    measured_voltage_v=trace['voltage'].tolist(),predicted_voltage_v=voltage.tolist(),voltage_rmse_v=metrics['voltage_rmse_v']))
                print(group,key,'RMS mV',round(metrics['voltage_rmse_v']*1000,2),flush=True)
        save(output/'report.json',results);save(output/'status.json',status)
    status['status']='whole original CC diagnostic complete';save(output/'status.json',status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('profile',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();run(a.profile,a.output)
