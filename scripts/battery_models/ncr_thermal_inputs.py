"""Compact measured forcing for multi-regime aging, with explicit storage gaps.

No capacity target determines forcing. Original timestamps and charge counters
are retained. Between logs only constant, published storage protocols are
filled (nominal temperature, last measured relaxed voltage); other gaps use
last measured conditions and are reported as uncertain boundary assumptions.
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csr_matrix

from .sources import save, digest
from .ncr_frozen_campaign import KNOWN_INPUTS, KNOWN, POLICY
from .ncr18650b import counter_throughput

BASE=Path('data/development/ncr-frozen-transfer-assessment-20261120-r1')


def counter_times(start_day, seconds, origin_day):
    """Match the inherited charge histogram's floating-point clock exactly.

Calendar duration moments use a relative clock for stable integration. Counter
bin ownership must instead retain the original absolute-add/subtract order:
reassociating it can move an edge sample into its neighbouring charge bin.
"""
    return float(start_day)+np.asarray(seconds,dtype=float)/86400-float(origin_day)


def integral_at(t, y, edges):
    """Piecewise constant right-endpoint quadrature, no time extrapolation."""
    dt=np.diff(t)
    if np.any(dt<0):raise ValueError('Nonmonotone quadrature clock')
    cumulative=np.r_[0.,np.cumsum(dt*y[1:])]
    return np.interp(edges,t,cumulative,left=0.,right=cumulative[-1])


def prepare(cell, output, seconds=1800., interval_temperature=False, reference_seconds=60., base_inputs=None, adaptive_load=None):
    policy=json.loads(POLICY.read_text())
    declared=next((r for r in policy['files'] if r['physical_cell']==cell),None)
    if declared is None:raise ValueError('Unknown physical cell: '+cell)
    role=declared['role']
    if role=='final_validation':raise ValueError('Sealed cell')
    folder=BASE/cell
    metadata=json.loads((folder/'metadata.json').read_text())
    initial=json.loads((folder/'initial.json').read_text())
    old=Path(base_inputs) if base_inputs else (KNOWN_INPUTS if cell in KNOWN else folder/'inputs')
    meta=json.loads((old/(cell+'-input.json')).read_text())
    if digest(Path(metadata['source']))!=metadata['source_sha256']:raise ValueError('Raw changed')
    # Preserve old fine intervals throughout reference characterizations.
    with np.load(old/(cell+'-input.npz')) as data:
        fine=data['edges']; days=data['days']; origin=metadata['references'][0]['absolute_day']
        keep=np.zeros(len(fine),bool);keep[0]=keep[-1]=True
        target=np.arange(fine[0],fine[-1],seconds/86400)
        keep[np.searchsorted(fine,target)]=True
        for test in metadata['tests']:
            if test['label'].startswith('RTP'):
                if reference_seconds<=60.:
                    keep|=(fine>=test['start_day']-origin)&(fine<=test['end_day']-origin)
                else:
                    targets=np.arange(max(fine[0],test['start_day']-origin),min(fine[-1],test['end_day']-origin),reference_seconds/86400)
                    keep[np.searchsorted(fine,targets)]=True
        repeat=json.loads((old/(cell+'-repeats.json')).read_text())['pairs']
        endpoints=[r[k] for r in repeat for k in ('first_start_day','first_day','second_start_day','second_day')]
        keep[np.searchsorted(fine,endpoints)]=True
        adaptive_report=None
        if adaptive_load is not None:
            from .adaptive_forcing import measured_edges
            keep,adaptive_report=measured_edges(fine,keep,metadata,adaptive_load)
        selected=np.flatnonzero(keep);edges=fine[selected];n=len(edges)-1
        # Sparse sum of original voltage quadratures, preserving all charge.
        mapping=np.searchsorted(selected,np.arange(len(fine)-1),side='right')-1
        aggregation=csr_matrix((np.ones(len(mapping)),(mapping,np.arange(len(mapping)))),shape=(n,len(mapping)))
        payload={}
        for key in ('dose','positive_m1','positive_m2'):
            a=csr_matrix((data[key+'_data'],data[key+'_indices'],data[key+'_indptr']),shape=tuple(data[key+'_shape']))
            b=(aggregation@a).tocsr()
            for field in ('data','indices','indptr'):payload[key+'_'+field]=getattr(b,field)
            payload[key+'_shape']=np.array(b.shape)
        payload['voltage']=data['voltage']
    mid=(edges[1:]+edges[:-1])/2+origin;dt=np.diff(edges)
    # Calendar time always runs, including unlogged storage. Observed test
    # means replace the gap boundary on their original physical intervals.
    sums=np.zeros((6,n));covered=np.zeros(n);gaps=[];missing_temperature=[]
    charge_tx=np.zeros(n);charge_q=np.zeros(n)
    last_end=edges[0];last_v=None;last_temp=None
    with h5py.File(metadata['source']) as source:
        for row in sorted(source['info'][:],key=lambda r:(float(r['startdatetime']),int(r['idtest']))):
            group=source['tests'][f"test_{int(row['idtest']):04}"]
            t=(float(row['startdatetime'])-origin)+group['test_time'][:].astype(float)/86400
            if t[0]>edges[-1]:break
            v=group['voltage'][:].astype(float);temp=group['temperature'][:].astype(float)
            # Existing adapter admits sub-.1 s duplicate/reversed samples.
            # They carry no positive duration; keep original charge quadrature.
            ok=np.r_[True,np.diff(np.maximum.accumulate(t))>0]
            t,v,temp=t[ok],v[ok],temp[ok]
            if not np.isfinite(v).all():raise ValueError('Invalid source voltage')
            invalid=(temp<=-273.15)|~np.isfinite(temp)
            if invalid.any():
                nominal=metadata['condition'].get('temperature_c')
                if nominal is None:raise ValueError('Missing measured temperature and no declared boundary')
                missing_temperature.append(dict(test=int(row['idtest']),samples=int(invalid.sum()),replacement_boundary_c=nominal,reason='Missing sensor channel; nominal protocol temperature assumed, raw unchanged'))
                temp=temp.copy();temp[invalid]=nominal
            if interval_temperature:
                raw_t=counter_times(row['startdatetime'],group['test_time'][:],origin)
                raw_temp=group['temperature'][:].astype(float)
                invalid=(raw_temp<=-273.15)|~np.isfinite(raw_temp)
                if invalid.any():
                    nominal=metadata['condition'].get('temperature_c')
                    if nominal is None:raise ValueError('Missing charge temperature boundary')
                    raw_temp[invalid]=nominal
                cumulative,_,_=counter_throughput(group['chargecap'][:])
                dq=np.diff(cumulative,prepend=0.)
                active=(raw_t>edges[0])&(raw_t<=edges[-1])&(dq>0)
                bins=np.searchsorted(edges,raw_t[active],side='left')-1
                charge_q+=np.bincount(bins,weights=dq[active],minlength=n)
                charge_tx+=np.bincount(bins,weights=dq[active]*(1-298.15/(raw_temp[active]+273.15)),minlength=n)
            label=row['expname'].decode()
            if last_v is None:
                last_v=float(v[0]);last_temp=float(temp[0])
            if t[0]>last_end:
                storage=metadata['condition'].get('kind')=='calendar_with_characterization'
                ambient=metadata['condition'].get('temperature_c') if storage else last_temp
                gaps.append(dict(start=last_end,end=t[0],voltage_v=last_v,temperature_c=ambient,
                                 boundary='published storage temperature / last measured voltage' if storage else 'last measured conditions; unobserved gap'))
            # Test overlap excluded from duration, but original load remains
            # unchanged and its previous counter/chronology audit is inherited.
            lo=np.maximum(edges[:-1],max(t[0],last_end));hi=np.minimum(edges[1:],t[-1])
            span=np.maximum(0.,hi-lo)
            x=1-298.15/(temp+273.15);z=v-3.7
            for k,y in enumerate((z,x,z*z,x*x,z*x,np.ones(len(t)))):
                value=integral_at(t,y,hi)-integral_at(t,y,lo)
                sums[k]+=np.where(span>0,value,0.)
            covered+=span
            last_end=max(last_end,t[-1]);last_v=float(v[-1]);last_temp=float(temp[-1])
    for gap in gaps:
        span=np.maximum(0.,np.minimum(edges[1:],gap['end'])-np.maximum(edges[:-1],gap['start']))
        z=gap['voltage_v']-3.7;x=1-298.15/(gap['temperature_c']+273.15)
        for k,y in enumerate((z,x,z*z,x*x,z*x,1.)):sums[k]+=span*y
        covered+=span
    if np.max(abs(covered-dt))>2e-8:raise ValueError(f'Calendar duration ledger failed: {np.max(abs(covered-dt))} at {np.argmax(abs(covered-dt))}')
    means=sums[:5]/sums[5]
    # Charge-weighted measured temperature per original test: compact
    # approximation explicitly qualified separately from calendar quadrature.
    tx=np.zeros(n);qw=np.zeros(n)
    for test in meta['tests']:
        row=next(r for r in metadata['tests'] if r['test']==test['test'])
        mask=(mid>=row['start_day'])&(mid<=row['end_day'])
        tx[mask]=1-298.15/(test['shell_charge_mean_c']+273.15);qw[mask]=1.
    tx[qw==0]=means[1,qw==0]
    if interval_temperature:
        tx=means[1].copy();active=charge_q>0;tx[active]=charge_tx[active]/charge_q[active]
        retained=csr_matrix((payload['dose_data'],payload['dose_indices'],payload['dose_indptr']),shape=tuple(payload['dose_shape']))
        error=float(np.max(abs(np.asarray(retained.sum(axis=1)).ravel()*3250-charge_q)))
        if error>1e-7:raise ValueError(f'Temperature quadrature lost charge: {error}')
    payload.update(edges=edges,calendar_moments=means,charge_temperature_coordinate=tx)
    output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output/(cell+'.npz'),**payload)
    save(output/(cell+'.json'),dict(cell=cell,protocol=metadata['protocol'],role=role,condition=metadata['condition'],
         initial=initial,repeat_rows=repeat,observations=json.loads((folder/'observations.json').read_text()),
         source=str(folder),raw_sha256=metadata['source_sha256'],input_sha256=digest(old/(cell+'-input.npz')),
         gaps=gaps,missing_temperature=missing_temperature,bin_seconds=seconds,reference_seconds=reference_seconds,base_inputs=str(old),adaptive_load=adaptive_report,interval_temperature=interval_temperature,calendar_duration_error_days=float(np.max(abs(covered-dt))),
         approximation='Calendar exponential uses first two joint voltage/inverse-temperature moments; charge retains original voltage quadrature, test charge-weighted temperature. Refine before acceptance.',
         final_opened=False))
    print(cell,n,'intervals',len(gaps),'gaps',flush=True)


def load(folder,cell):
    case=json.loads((folder/(cell+'.json')).read_text())
    with np.load(folder/(cell+'.npz')) as data:case.update({k:data[k] for k in data.files})
    for key in ('dose','positive_m1','positive_m2'):
        case[key]=csr_matrix((case.pop(key+'_data'),case.pop(key+'_indices'),case.pop(key+'_indptr')),shape=tuple(case.pop(key+'_shape')))
    case['dt']=np.diff(case['edges'])
    return case


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--cells',nargs='+',required=True);p.add_argument('--seconds',type=float,default=1800.)
    p.add_argument('--interval-temperature',action='store_true')
    p.add_argument('--reference-seconds',type=float,default=60.)
    p.add_argument('--base-inputs',type=Path,help='Explicit raw-counter grid; required to refine below the inherited grid resolution')
    p.add_argument('--adaptive-load',type=float,nargs=3,metavar=('CURRENT_A','VOLTAGE_V','TEMPERATURE_K'),help='Bound total raw I/V/T variation within selected intervals; finest input grid remains the resolution floor')
    p.add_argument('--continue-on-refusal',action='store_true')
    a=p.parse_args()
    for cell in a.cells:
        if (a.output/(cell+'.json')).exists():continue
        try:prepare(cell,a.output,a.seconds,a.interval_temperature,a.reference_seconds,a.base_inputs,a.adaptive_load)
        except ValueError as error:
            if not a.continue_on_refusal:raise
            path=a.output/'refusals.json';refused=json.loads(path.read_text()) if path.exists() else []
            refused.append(dict(cell=cell,reason=str(error),source_sha256=digest(Path(__file__))))
            save(path,refused);print(cell,'REFUSED',str(error),flush=True)
