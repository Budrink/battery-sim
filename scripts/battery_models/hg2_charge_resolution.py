"""Audit 30 s sampled HG2 current against source cumulative charge counters.

This does not repair current, SOC, heat or chemistry. It quantifies which part
of open-loop charge drift cannot be inferred from the sampled current alone.
Only the nine already-exposed lifetime development cells are permitted.
"""
import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .hg2_lifetime_feedback import positive_charge
from .sources import digest, save


def charge_at(time,current,query,positive=False):
    t,i,q=map(np.asarray,(time,current,query))
    if np.any(q<t[0]) or np.any(q>t[-1]):raise ValueError('Query outside measured clock')
    dt=np.diff(t)
    if positive:
        base=positive_charge(t,i)
    else:
        if np.any(dt<=0):raise ValueError('Increasing clock required')
        base=np.r_[0.,np.cumsum(dt*(i[:-1]+i[1:])/7200)]
    index=(np.searchsorted(t,q,side='right')-1).clip(0,len(t)-2)
    u=q-t[index];start=i[index];slope=(i[index+1]-start)/dt[index]
    local=start*u+.5*slope*u*u
    if positive:
        changing=abs(slope)>1e-12
        local=np.maximum(start,0)*u
        local[changing]=(np.maximum(start[changing]+slope[changing]*u[changing],0)**2-
                         np.maximum(start[changing],0)**2)/(2*slope[changing])
    return base[index]+local/3600


def audit(output):
    source=Path('data/calibration/hg2-thermal-lifetime-20261119-r1')
    policy_path=Path('data/calibration/hg2-thermal-windows-20261119-r7/policy.json')
    policy=json.loads(policy_path.read_text());archive=Path('data/experiments/hg2-kit-v2/raw/cell_eocv2.zip')
    output.mkdir(parents=True,exist_ok=False);(output/'source.py').write_text(Path(__file__).read_text())
    reports={}
    with ZipFile(archive) as z:
        for case in policy['cases']:
            cid=case['id'];path=source/(cid+'.npz')
            with np.load(path) as a:t=a['absolute_timestamp_s'];i=a['current_a']
            with z.open('cell_eocv2_'+cid+'.csv') as f:events=list(csv.DictReader(io.TextIOWrapper(f),delimiter=';'))
            event_t=np.array([float(e['timestamp_s']) for e in events])
            if np.any(np.diff(event_t)<=0):raise ValueError('Source event ends are not increasing')
            available=(event_t>=t[0])&(event_t<=t[-1])
            ids=np.flatnonzero(available)
            if len(ids)<3:raise ValueError('Insufficient complete counter intervals')
            clock=event_t[ids];start=clock[:-1];end=clock[1:]
            counter_positive=np.array([float(events[j]['total_q_chg_sum_Ah']) for j in ids])
            counter_negative=np.array([float(events[j]['total_q_dischg_sum_Ah']) for j in ids])
            if not np.isfinite(counter_positive).all() or not np.isfinite(counter_negative).all():
                raise ValueError('Nonfinite source cumulative counter')
            observed_positive=np.diff(counter_positive)
            observed_negative=np.diff(counter_negative)
            observed=observed_positive-observed_negative
            # Do not use cyc_duration or delta_q: a run can encompass pauses or
            # multiple legs while delta_q describes only the last charging leg.
            sampled=charge_at(t,i,end)-charge_at(t,i,start)
            sampled_positive=charge_at(t,i,end,True)-charge_at(t,i,start,True)
            kind=np.array([int(events[j]['cyc_condition']) for j in ids[1:]])
            error=sampled-observed;per_kind={}
            for key,mask in [('all',np.ones(len(start),dtype=bool)),('regular',kind==1),('other',kind==0),('checkup_rt',kind==2)]:
                per_kind[key]=dict(events=int(mask.sum()),source_net_ah=float(observed[mask].sum()),
                    sampled_net_ah=float(sampled[mask].sum()),net_discrepancy_ah=float(error[mask].sum()),
                    positive_discrepancy_ah=float((sampled_positive-observed_positive)[mask].sum()),
                    per_event_rmse_ah=float(np.sqrt(np.mean(error[mask]**2))) if mask.any() else None,
                    per_event_max_abs_ah=float(np.max(abs(error[mask]))) if mask.any() else None)
            np.savez_compressed(output/(cid+'.npz'),start_s=start,end_s=end,source_net_ah=observed,
                sampled_net_ah=sampled,source_positive_ah=observed_positive,sampled_positive_ah=sampled_positive,cyc_condition=kind)
            reports[cid]=dict(source=str(path),source_sha256=digest(path),intervals=len(start),by_phase=per_kind,
                covered_days=float(np.sum(end-start)/86400),total_log_days=float((t[-1]-t[0])/86400),
                source_counter_decreases=dict(positive=int(np.sum(observed_positive<-.011)),negative=int(np.sum(observed_negative<-.011))),
                rounding_bound_net_total_ah=.02,
                phase_assignment='End-event label only; an interval may include an intervening rest/checkup',
                exclusion='Only counter intervals outside current-log coverage; no residual filtering')
            print(cid,per_kind['all'],flush=True)
    save(output/'report.json',dict(cases=reports,policy=str(policy_path),policy_sha256=digest(policy_path),
        source_events=str(archive),source_events_sha256=digest(archive),final_validation_opened=False,
        interpretation='Input quadrature discrepancy; source event charge is an observation, not a microscopic side-reaction law',
        method='Exact primitive of piecewise-linear 30s current between consecutive event timestamps; compare differences of cumulative positive/negative counters; zero crossings integrated',
        limitations='Cumulative source counters rounded to .01Ah: net endpoint uncertainty <=.02Ah; 30s bin-mean current may smooth opposing-sign phases. End-event label is not an exact phase mask. No SOC reset, current correction or heat added.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    args=parser.parse_args();audit(args.output)
