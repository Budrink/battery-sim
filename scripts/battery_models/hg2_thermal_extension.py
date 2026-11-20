"""Prepare preselected new thermal-condition prefixes with measured bath input.

These cells' aging summaries were exposed previously. New temperature histories
are a development transfer screen, never independent whole-cell validation.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scripts.hg2.thermal_series import EPOCH
from .sources import digest,save


def prepare(plan_path,prefixes,pools,output):
    plan=json.loads(plan_path.read_text())
    if plan['model_id']!='lg-inr18650hg2' or plan['parameters_refitted'] or plan['final_validation_opened']:
        raise ValueError('Predeclared frozen development screen required')
    for path,expected in plan['profiles'].items():
        if digest(Path(path))!=expected:raise ValueError('Frozen component changed')
    series_path=Path('data/calibration/hg2-series-004/series.json')
    catalog={c['cell_id']:c for c in json.loads(series_path.read_text())['cases']}
    output.mkdir(parents=True,exist_ok=False);cases=[];pool_hashes={}
    for cid in plan['cells']:
        item=catalog[cid];bath=int(item['configuration']['age_temp'])
        if bath not in (25,40):raise ValueError('Outside warm model support')
        path=prefixes/('cell_log_age_30s_'+cid+'.csv');receipt=json.loads(path.with_suffix('.source.json').read_text())
        if (receipt['archive']!=plan['source_archive'] or receipt['prefix_days']!=plan['prefix_days'] or
                receipt['member']!=path.name or digest(path)!=receipt['sha256']):
            raise ValueError('Unverified predeclared prefix')
        raw=np.loadtxt(path,delimiter=';',skiprows=1,usecols=(0,1,3,4,5))
        if not np.isfinite(raw).all() or np.any(np.diff(raw[:,0])!=30.):raise ValueError('Invalid original30s source')
        t=raw[:,0]+EPOCH
        pool_path=pools/(str(bath)+'.f64');meta_path=pools/(str(bath)+'.json')
        pool=np.memmap(pool_path,dtype=np.float64,mode='r').reshape(-1,2)
        meta=json.loads(meta_path.read_text())
        if len(pool)!=meta['rows'] or t[0]<pool[0,0] or t[-1]>pool[-1,0]:raise ValueError('Incomplete bath coverage')
        pool_hashes[str(pool_path)]=digest(pool_path);pool_hashes[str(meta_path)]=digest(meta_path)
        ix=np.searchsorted(pool[:,0],t).clip(1,len(pool)-1);gap=pool[ix,0]-pool[ix-1,0]
        uncertain=gap>90.;last=-np.inf
        for j in range(len(t)):
            if uncertain[j]:last=t[j]
            uncertain[j]|=t[j]-last<=3600.
        np.savez_compressed(output/(cid+'.npz'),absolute_timestamp_s=t,current_a=raw[:,2],
            voltage_v=raw[:,1],measured_k=raw[:,3]+273.15,soc_percent=raw[:,4],
            bath_k=np.interp(t,pool[:,0],pool[:,1])+273.15,uncertain_bath=uncertain)
        cases.append(dict(id=cid,split='new thermal-condition development',bath_target_c=bath,
            configuration=item['configuration'],inputs={str(path):digest(path)},rows=len(t),
            bath_gap_max_s=float(gap.max()),uncertain_bath_rows=int(uncertain.sum()),
            prepared_input_sha256=digest(output/(cid+'.npz'))))
    save(output/'policy.json',dict(cases=cases,plan=str(plan_path),plan_sha256=digest(plan_path),
        profiles=plan['profiles'],series_sha256=digest(series_path),pool_inputs=pool_hashes,
        final_validation_opened=False,parameters_refitted=False,scope=plan['scope'],
        limits='No residual-selected window. Actual bath interpolation gaps+1h marked; checkups outside nominal bath remain a boundary limitation. Publisher SOC is an input, not a closed SOC prediction.'))
    (output/'source.py').write_text(Path(__file__).read_text())
    print(json.dumps(cases,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('plan','prefixes','pools','output'):p.add_argument(name,type=Path)
    a=p.parse_args();prepare(a.plan,a.prefixes,a.pools,a.output)
