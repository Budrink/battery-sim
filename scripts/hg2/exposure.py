"""Causal EOC exposure diagnostics; endpoint temperatures are NOT complete T(t)."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np
from .dataset import rows
from .fetch import digest
from .model import load_cases
from .calibrate import atomic_json


def prepare(series_path, raw, output):
    if output.exists(): raise FileExistsError(output)
    series,cases=load_cases(series_path)
    source=json.loads(Path(series['source_manifest']).read_text())
    archive_path=raw/'cell_eocv2.zip'
    expected=next(f['sha256'] for f in source['files'] if Path(f['path']).name==archive_path.name)
    if digest(archive_path)!=expected: raise ValueError('EOC source checksum mismatch')
    result=dict(series=str(series_path),series_sha256=digest(series_path),archive_sha256=expected,
                method='Per-checkup-interval positive-charge-weighted mean of EOC start/end temperatures, operation only.',
                caveat='No interior cycle-temperature reconstruction; no future endpoints; non-operation charge kept separately.',cases={})
    with zipfile.ZipFile(archive_path) as archive:
        for c in cases:
            member='cell_eocv2_'+c['id']+'.csv'
            observations=list(rows(archive,member))
            time=np.array([float(r['timestamp_s']) for r in observations])
            if np.any(np.diff(time)<=0): raise ValueError('EOC timestamps not increasing')
            q=np.array([float(r['total_q_chg_sum_Ah']) for r in observations])
            op=np.array([float(r['total_q_chg_cyc_OT_Ah']) for r in observations])
            if np.any(np.diff(q)<0) or np.any(np.diff(op)<0): raise ValueError('EOC throughput counter decreased')
            weights=np.r_[0.,np.diff(op)]
            t1=np.array([float(r['t_start_degC']) for r in observations])
            t2=np.array([float(r['t_end_degC']) for r in observations])
            valid=np.isfinite(t1)&np.isfinite(t2)&(t1>-10)&(t2>-10)&(t1<80)&(t2<80)
            numer=np.cumsum(weights*np.where(valid,(t1+t2)/2,0.))
            denom=np.cumsum(weights*valid)
            index=np.searchsorted(time,c['time'])
            if np.any(index>=len(time)) or np.any(time[index]!=c['time']):raise ValueError('Exact source checkup timestamp missing')
            first=index[0]
            previous=np.r_[first,index[:-1]]
            valid_q=denom[index]-denom[previous]
            op_q=op[index]-op[previous];total=q[index]-q[previous]
            temp=np.full(len(index),float(c['configuration']['age_temp']))
            np.divide(numer[index]-numer[previous],valid_q,out=temp,where=valid_q>0)
            fraction=np.zeros(len(index));np.divide(op_q,total,out=fraction,where=total>0)
            if np.any(fraction>1.001):raise ValueError('Operation charge exceeds total charge')
            result['cases'][c['id']]=dict(timestamp_s=c['time'].tolist(),temperature_c=temp.tolist(),
                operation_charge_fraction=fraction.tolist(),positive_operation_charge_ah=op_q.tolist(),
                positive_other_charge_ah=(total-op_q).tolist(),missing_temperature_charge_ah=(op_q-valid_q).tolist(),
                source_member_sha256=hashlib.sha256(archive.read(member)).hexdigest())
    atomic_json(output,result)
    print(json.dumps(dict(cells=len(cases),output=str(output))))


def attach(cases, path, series_path):
    data=json.loads(path.read_text())
    if data['series_sha256']!=digest(series_path):raise ValueError('Exposure series mismatch')
    from .response import features
    for c in cases:
        e=data['cases'][c['id']]
        if not np.array_equal(e['timestamp_s'],c['time']): raise ValueError('Exposure timestamps differ')
        f=[]
        for t in e['temperature_c']:
            cfg=dict(c['configuration'],age_temp=str(t));f.append(features(cfg))
        c['stress_features']=np.array(f)
        c['operation_fraction']=np.array(e['operation_charge_fraction'])
        c['interval_exposure']=True
        # Full-window RT non-operation charge includes diagnostic CU and handling.
        c['checkup_features']=features(dict(c['configuration'],age_type='1'))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--series',type=Path,default=Path('data/calibration/hg2-series-002/series.json'))
    p.add_argument('--raw',type=Path,default=Path('data/experiments/hg2-kit-v2/raw'))
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();prepare(a.series,a.raw,a.output)
