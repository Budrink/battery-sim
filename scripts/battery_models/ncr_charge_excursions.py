"""Causal charge-excursion forcing, from measured counters and current sign.

Progress counts charge since the last measured discharge, carried across log
boundaries. No future half-cycle size, capacity target, protocol label or cell
identity enters the law. Exposure is q*exp(beta*(V-3.7)+gamma*log(progress)
+theta*(1-298.15/T)), optionally multiplied by
((1+abs(I)/3.25 A)/1.5)^current_power. Joint quadrature preserves correlations
and second moments; neither cell identity nor a capacity target is a feature.
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from .ncr18650b import counter_throughput
from .ncr_thermal_inputs import BASE, counter_times
from .ncr_frozen_campaign import POLICY
from .sources import digest,save
from .electrical_potential import remove_fresh_series_drop

PROBES=np.array([[0.,0.,0.],[13.,0.,0.],[7.,.5,-20.],[10.,1.,40.]])


def progress_midpoints(cumulative,current,carry=0.):
    """Charge in Ah at increment midpoints; discharge resets the excursion."""
    q=np.asarray(cumulative,dtype=float);current=np.asarray(current,dtype=float)
    dq=np.diff(q,prepend=0.)
    if q.ndim!=1 or q.shape!=current.shape or np.any(dq<0) or carry<0 or not np.isfinite(q+current).all():raise ValueError('Invalid charge counter/current')
    discharge=current<-.01
    reset=np.maximum.accumulate(np.where(discharge,q,-carry))
    end=q-reset
    # Rare positive counter roundoff during discharge remains in the ledger,
    # assigned to a new infinitesimal excursion rather than deleted.
    mid=np.where(discharge,dq/2,end-dq/2)
    if np.any(mid[dq>0]<=0):raise ValueError('Nonpositive charge excursion')
    return mid,float(end[-1])


def exposure(joint,coefficients,n):
    c=np.asarray(coefficients);mean=joint['mean'];cov=joint['covariance'];dimension=mean.shape[1]
    if len(c)<dimension:c=np.pad(c,(0,dimension-len(c)))
    if len(c)>dimension:
        if np.any(c[dimension:]!=0):raise ValueError('Missing measured forcing dimension')
        c=c[:dimension]
    var=sum(c[k]**2*cov[:,k] for k in range(dimension));column=dimension
    for i in range(dimension):
        for j in range(i+1,dimension):
            var+=2*c[i]*c[j]*cov[:,column];column+=1
    if np.min(var,initial=0)<-1e-6:raise ValueError('Joint covariance not positive')
    weights=joint['weight']*np.exp(mean@c)*(1+.5*np.maximum(var,0.))
    return np.bincount(joint['row'],weights=weights,minlength=n)


def prepare(cell,inputs,output,vstep=.025,lstep=.25,rate_conditioned=False,rate_step=.1,electrical_path=None):
    declared=next(r for r in json.loads(POLICY.read_text())['files'] if r['physical_cell']==cell)
    if declared['role']=='final_validation':raise ValueError('Sealed cell')
    case=json.loads((inputs/(cell+'.json')).read_text());metadata=json.loads((BASE/cell/'metadata.json').read_text())
    if digest(Path(metadata['source']))!=metadata['source_sha256']:raise ValueError('Raw changed')
    electrical=json.loads(electrical_path.read_text()) if electrical_path else None
    with np.load(inputs/(cell+'.npz')) as data:
        edges=data['edges'];rowptr=data['dose_indptr'];dose=data['dose_data'];expected=np.add.reduceat(np.r_[dose,0.],np.minimum(rowptr[:-1],len(dose)))
        empty=np.diff(rowptr)==0;expected[empty]=0.
    origin=metadata['references'][0]['absolute_day'];n=len(edges)-1
    vbins=int(round(6/vstep));lbins=int(round(50/lstep));rbins=int(round(6/rate_step)) if rate_conditioned else 1
    dimension=4 if rate_conditioned else 3
    probes_in=np.c_[PROBES,np.zeros(len(PROBES))] if rate_conditioned else PROBES
    if rate_conditioned:probes_in=np.r_[probes_in,[[7.,.5,20.,-4.],[7.,.5,-20.,4.]]]
    parts=[];carry=0.;exact=np.zeros((len(probes_in),n));noise=0.
    with h5py.File(metadata['source']) as f:
        for row in sorted(f['info'][:],key=lambda r:(float(r['startdatetime']),int(r['idtest']))):
            g=f['tests'][f"test_{int(row['idtest']):04}"]
            t=counter_times(row['startdatetime'],g['test_time'][:],origin)
            if t[0]>edges[-1]:break
            q,_,_=counter_throughput(g['chargecap'][:]);dq=np.diff(q,prepend=0.);current=g['current'][:].astype(float)
            progress,carry=progress_midpoints(q,current,carry)
            active=(t>edges[0])&(t<=edges[-1])&(dq>0)
            if not active.any():continue
            v=g['voltage'][:].astype(float)[active];temp=g['temperature'][:].astype(float)[active]
            bad=(temp<=-273.15)|~np.isfinite(temp)
            if bad.any():
                nominal=metadata['condition'].get('temperature_c')
                if nominal is None:raise ValueError('Missing temperature boundary')
                temp[bad]=nominal
            if electrical is not None:
                v=remove_fresh_series_drop(v,current[active],temp,
                    electrical['cells'][cell]['r_25_ohm'],electrical['theta_r'])
            log=np.log(progress[active]/3.25);x=1-298.15/(temp+273.15);z=v-3.7;weight=dq[active]/3250
            timebin=np.searchsorted(edges,t[active],side='left')-1
            vi=np.floor((v+1)/vstep).astype(np.int64);li=np.floor((log+40)/lstep).astype(np.int64)
            if np.any(vi<0)|np.any(vi>=vbins)|np.any(li<0)|np.any(li>=lbins):raise ValueError('Joint quadrature range exceeded; no clipping')
            packed=(timebin*vbins+vi)*lbins+li
            features=np.column_stack([z,log,x])
            if rate_conditioned:
                # Smooth finite rate response at zero current. Counter weights
                # and their original ownership remain unchanged, including
                # the previously audited sign-boundary counter increments.
                rate=np.log((1+np.abs(current[active])/3.25)/1.5)
                ri=np.floor((rate+1)/rate_step).astype(np.int64)
                if np.any(ri<0)|np.any(ri>=rbins):raise ValueError('Current quadrature range exceeded; no clipping')
                packed=packed*rbins+ri;features=np.column_stack([features,rate])
            key,group=np.unique(packed,return_inverse=True)
            products=[features[:,i]**2 for i in range(dimension)]+[features[:,i]*features[:,j] for i in range(dimension) for j in range(i+1,dimension)]
            moments=np.vstack([np.bincount(group,weights=weight*y,minlength=len(key)) for y in [np.ones(len(z)),*features.T,*products]])
            parts.append((key,moments))
            for j,c in enumerate(probes_in):exact[j]+=np.bincount(timebin,weights=weight*np.exp(features@c),minlength=n)
            noise+=float(dq[active & (current<-.01)].sum())
    packed=np.concatenate([a[0] for a in parts]);moments=np.concatenate([a[1] for a in parts],axis=1)
    key,group=np.unique(packed,return_inverse=True)
    totals=np.array([np.bincount(group,weights=m,minlength=len(key)) for m in moments]);del parts,moments,packed,group
    weight=totals[0];mean=(totals[1:1+dimension]/weight).T
    products=totals[1+dimension:]/weight
    mean_products=[mean[:,i]**2 for i in range(dimension)]+[mean[:,i]*mean[:,j] for i in range(dimension) for j in range(i+1,dimension)]
    covariance=(products-np.array(mean_products)).T
    joint=dict(row=(key//(vbins*lbins*rbins)).astype(np.int32),weight=weight,mean=mean.astype(np.float32),covariance=covariance.astype(np.float32))
    reconstructed=np.bincount(joint['row'],weights=weight,minlength=n)
    ledger=float(np.max(abs(reconstructed-expected))*3250)
    if ledger>1e-7:raise ValueError(f'Charge ledger differs: {ledger}Ah')
    probes=[]
    for j,c in enumerate(probes_in):
        approximate=exposure(joint,c,n);error=approximate-exact[j]
        probes.append(dict(coefficients=c.tolist(),integrated_relative_error=float(error.sum()/exact[j].sum()),
            l1_relative_error=float(abs(error).sum()/exact[j].sum()),max_interval_absolute_error=float(max(abs(error)))))
    output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output/(cell+'.npz'),**joint)
    save(output/(cell+'.json'),dict(cell=cell,raw_sha256=metadata['source_sha256'],input_sha256=digest(inputs/(cell+'.npz')),
         source_sha256=digest(Path(__file__)),potential_law='fresh-ohmic' if electrical else 'terminal',electrical_sha256=digest(electrical_path) if electrical_path else None,potential_source_sha256=digest(Path(__file__).with_name('electrical_potential.py')),voltage_step=vstep,log_excursion_step=lstep,current_log_step=rate_step if rate_conditioned else None,rate_conditioned=rate_conditioned,entries=len(weight),
         counter_max_error_ah=ledger,positive_counter_during_discharge_ah=noise,probes=probes,
         scope='Causal measured charge excursion, finite counter quadrature; no capacity or future load in forcing'))
    print(cell,len(weight),'entries','probe L1',max(p['l1_relative_error'] for p in probes),flush=True)


def attach(case,folder,inputs):
    cell=case['cell'];metadata=json.loads((folder/(cell+'.json')).read_text())
    if metadata['input_sha256']!=digest(inputs/(cell+'.npz')):raise ValueError('Excursion/input grid identity mismatch')
    with np.load(folder/(cell+'.npz')) as arrays:case['joint']={k:arrays[k] for k in arrays.files}
    case['joint_metadata']=metadata
    for key in ('dose','positive_m1','positive_m2','voltage'):case.pop(key,None)
    return case


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--cells',nargs='+',required=True);p.add_argument('--voltage-step',type=float,default=.025);p.add_argument('--log-step',type=float,default=.25)
    p.add_argument('--rate-conditioned',action='store_true');p.add_argument('--rate-step',type=float,default=.1)
    p.add_argument('--electrical',type=Path,help='Explicit fresh series-IR correction; omitted means original terminal potential')
    a=p.parse_args()
    for c in a.cells:
        if (a.output/(c+'.json')).exists():continue
        prepare(c,a.inputs,a.output,a.voltage_step,a.log_step,a.rate_conditioned,a.rate_step,a.electrical)
