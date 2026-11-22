"""Duration-weighted joint voltage/temperature forcing for calendar aging.

Split measured right-endpoint intervals at model edges before compression.
Published/declared gaps retain the existing explicit boundary assumptions.
Narrow joint bins avoid expanding an exponential about a whole cycling bin.
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from .ncr_charge_excursions import exposure
from .ncr_thermal_inputs import BASE
from .sources import digest, save
from .electrical_potential import remove_fresh_series_drop


def segments(t, voltage, temperature, edges, lower):
    """Exact durations for the inherited piecewise-constant source boundary."""
    t=np.asarray(t);voltage=np.asarray(voltage);temperature=np.asarray(temperature)
    if len(t)<2 or np.any(np.diff(t)<=0):raise ValueError('Strict source clock required')
    lo=max(float(t[0]),float(edges[0]),lower);hi=min(float(t[-1]),float(edges[-1]))
    if hi<=lo:return np.empty(0,dtype=np.int32),np.empty(0),np.empty((0,2))
    cuts=np.unique(np.r_[lo,t[(t>lo)&(t<hi)],edges[(edges>lo)&(edges<hi)],hi])
    source=np.searchsorted(t,cuts[1:],side='left')
    row=np.searchsorted(edges,cuts[:-1],side='right')-1
    return row,np.diff(cuts),np.c_[voltage[source]-3.7,1-298.15/(temperature[source]+273.15)]


def prepare(cell,inputs,output,voltage_step=.025,thermal_step=.001,electrical_path=None):
    case=json.loads((inputs/(cell+'.json')).read_text())
    if case['role']=='final_validation':raise ValueError('Sealed cell')
    metadata=json.loads((BASE/cell/'metadata.json').read_text())
    if digest(Path(metadata['source']))!=metadata['source_sha256']:raise ValueError('Raw changed')
    electrical=json.loads(electrical_path.read_text()) if electrical_path else None
    with np.load(inputs/(cell+'.npz')) as a:edges=a['edges']
    origin=metadata['references'][0]['absolute_day'];n=len(edges)-1
    vcount=int(np.ceil(6/voltage_step));tcount=int(np.ceil(2/thermal_step))
    probes=np.array([[0.,0.],[8.,0.],[15.,80.],[7.,20.],[0.,80.]])
    exact=np.zeros((len(probes),n));parts=[]

    def add(row,weight,features):
        if not len(row):return
        vi=np.floor((features[:,0]+4.7)/voltage_step).astype(np.int64)
        ti=np.floor((features[:,1]+1)/thermal_step).astype(np.int64)
        if np.any(vi<0)|np.any(vi>=vcount)|np.any(ti<0)|np.any(ti>=tcount):raise ValueError('Calendar quadrature range exceeded')
        packed=(row*vcount+vi)*tcount+ti;key,group=np.unique(packed,return_inverse=True)
        z,x=features.T
        moments=np.vstack([np.bincount(group,weights=weight*y,minlength=len(key)) for y in (np.ones(len(row)),z,x,z*z,x*x,z*x)])
        parts.append((key,moments))
        for j,p in enumerate(probes):exact[j]+=np.bincount(row,weights=weight*np.exp(features@p),minlength=n)

    last_end=float(edges[0])
    with h5py.File(metadata['source']) as source:
        for record in sorted(source['info'][:],key=lambda r:(float(r['startdatetime']),int(r['idtest']))):
            group=source['tests'][f"test_{int(record['idtest']):04}"]
            t=float(record['startdatetime'])-origin+group['test_time'][:].astype(float)/86400
            if t[0]>edges[-1]:break
            keep=np.r_[True,np.diff(np.maximum.accumulate(t))>0]
            t=t[keep];v=group['voltage'][:].astype(float)[keep];temperature=group['temperature'][:].astype(float)[keep]
            missing=(temperature<=-273.15)|~np.isfinite(temperature)
            if missing.any():
                nominal=metadata['condition'].get('temperature_c')
                if nominal is None:raise ValueError('Missing temperature boundary')
                temperature[missing]=nominal
            if not np.isfinite(v).all():raise ValueError('Invalid voltage')
            if electrical is not None:
                v=remove_fresh_series_drop(v,group['current'][:].astype(float)[keep],temperature,
                    electrical['cells'][cell]['r_25_ohm'],electrical['theta_r'])
            add(*segments(t,v,temperature,edges,last_end));last_end=max(last_end,float(t[-1]))
    for gap in case['gaps']:
        add(*segments([gap['start'],gap['end']],[gap['voltage_v']]*2,[gap['temperature_c']]*2,edges,float(edges[0])))
    packed=np.concatenate([p[0] for p in parts]);moments=np.concatenate([p[1] for p in parts],axis=1)
    key,group=np.unique(packed,return_inverse=True)
    totals=np.array([np.bincount(group,weights=m,minlength=len(key)) for m in moments])
    weight=totals[0];mean=(totals[1:3]/weight).T;z,x=mean.T
    covariance=(totals[3:]/weight-np.array([z*z,x*x,z*x])).T
    joint=dict(row=(key//(vcount*tcount)).astype(np.int32),weight=weight,mean=mean.astype(np.float32),covariance=covariance.astype(np.float32))
    duration_error=float(max(abs(np.bincount(joint['row'],weights=weight,minlength=n)-np.diff(edges))))
    if duration_error>2e-8:raise ValueError(f'Duration ledger mismatch: {duration_error} days')
    checks=[]
    for i,p in enumerate(probes):
        error=exposure(joint,p,n)-exact[i]
        checks.append(dict(coefficients=p.tolist(),relative_l1=float(abs(error).sum()/exact[i].sum())))
    output.mkdir(parents=True,exist_ok=True);np.savez_compressed(output/(cell+'.npz'),**joint)
    save(output/(cell+'.json'),dict(cell=cell,input_sha256=digest(inputs/(cell+'.npz')),raw_sha256=metadata['source_sha256'],source_sha256=digest(Path(__file__)),potential_law='fresh-ohmic' if electrical else 'terminal',electrical_sha256=digest(electrical_path) if electrical_path else None,potential_source_sha256=digest(Path(__file__).with_name('electrical_potential.py')),duration_error_days=duration_error,entries=len(weight),voltage_step=voltage_step,thermal_step=thermal_step,probes=checks,scope='Measured duration quadrature; inherited explicit gap boundaries assume zero current; fresh-ohmic removes only independently characterized fresh series IR, not full polarization; no capacity target'))
    print(cell,len(weight),'duration error',duration_error,'probe L1',max(c['relative_l1'] for c in checks),flush=True)


def attach(case,folder,inputs):
    cell=case['cell'];metadata=json.loads((folder/(cell+'.json')).read_text())
    if metadata['input_sha256']!=digest(inputs/(cell+'.npz')):raise ValueError('Calendar/input grid mismatch')
    with np.load(folder/(cell+'.npz')) as a:case['calendar_joint']={k:a[k] for k in a.files}
    case['calendar_joint_metadata']=metadata
    return case


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    parser.add_argument('--inputs',type=Path,required=True);parser.add_argument('--cells',nargs='+',required=True)
    parser.add_argument('--voltage-step',type=float,default=.025);parser.add_argument('--thermal-step',type=float,default=.001)
    parser.add_argument('--electrical',type=Path,help='Explicit fresh series-IR correction; omitted means original terminal potential')
    args=parser.parse_args()
    for cell in args.cells:
        if not (args.output/(cell+'.json')).exists():prepare(cell,args.inputs,args.output,args.voltage_step,args.thermal_step,args.electrical)
