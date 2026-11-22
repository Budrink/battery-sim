"""Measured load-transient exposure; optional research hypothesis, not heat.

tau*z'=I-z, E'= (I-z)^2. tau is frozen from fresh electrical characterization.
The exact held-current integral is split at physical model edges. Its only
fitted strength enters the existing finite A->L stock, not an extra inventory.
Unlogged gaps use the inherited boundary with I=0, explicitly recorded below.
"""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.linalg import solve_banded

from .ncr_charge_excursions import exposure
from .ncr_thermal_inputs import BASE
from .ncr18650b import counter_throughput
from .causal_excursion import completed_charge
from .sources import digest, save
from .transient_load import threshold_weight
from .electrical_potential import remove_fresh_series_drop
from .mixed_radix import encode as bin_keys

SOURCE_SNAPSHOT={name:Path(__file__).with_name(name).read_bytes() for name in
    ('ncr_pulse_exposure.py','mixed_radix.py','electrical_potential.py','transient_load.py','causal_excursion.py','ncr18650b.py','ncr_charge_excursions.py','ncr_thermal_inputs.py')}
SOURCE_IDENTITIES={name:hashlib.sha256(body).hexdigest() for name,body in SOURCE_SNAPSHOT.items()}


def held_filter(dt, current, tau, initial=0.):
    """Exact scalar memory and nonnegative squared departure per held interval."""
    dt=np.asarray(dt,dtype=float);current=np.asarray(current,dtype=float)
    if dt.ndim!=1 or current.shape!=dt.shape or np.any(dt<=0) or tau<=0 or not np.isfinite(tau+initial) or not np.isfinite(dt+current).all():
        raise ValueError('Invalid transient-load boundary')
    if not len(dt):return np.empty(0),float(initial)
    decay=np.exp(-dt/tau);rhs=-np.expm1(-dt/tau)*current
    rhs[0]+=decay[0]*initial
    ab=np.zeros((2,len(dt)));ab[0]=1.;ab[1,:-1]=-decay[1:]
    end=solve_banded((1,0),ab,rhs,overwrite_ab=True,overwrite_b=True,check_finite=False)
    start=np.r_[initial,end[:-1]]
    weight=(current-start)**2*tau/2*(-np.expm1(-2*dt/tau))
    return weight,float(end[-1])


def prepare(cell,inputs,output,electrical_path,voltage_step=.025,thermal_step=.001,potential='terminal',charge_depth=False,depth_step=.25,discharge_loaded=False,rate_step=.1,clock='reference-transport',threshold_a=0.):
    case=json.loads((inputs/(cell+'.json')).read_text())
    if case['role']=='final_validation':raise ValueError('Sealed cell')
    metadata=json.loads((BASE/cell/'metadata.json').read_text())
    if digest(Path(metadata['source']))!=metadata['source_sha256']:raise ValueError('Raw changed')
    source_folder=output/'source';source_folder.mkdir(parents=True,exist_ok=True)
    for name,body in SOURCE_SNAPSHOT.items():
        destination=source_folder/name
        if destination.exists() and destination.read_bytes()!=body:raise ValueError('Forcing source changed; preserve this folder and use a new output')
        if not destination.exists():destination.write_bytes(body)
    save(source_folder/'identity.json',SOURCE_IDENTITIES)
    electrical=json.loads(electrical_path.read_text())
    if clock not in ('reference-transport','fast-polarization'):raise ValueError('Unknown independently frozen pulse clock')
    if threshold_a<0 or not np.isfinite(threshold_a):raise ValueError('Finite nonnegative physical threshold required')
    tau=electrical['reference_tau_25_s'] if clock=='reference-transport' else electrical['common']['fast_tau_s']
    if potential not in ('terminal','fresh-ohmic'):raise ValueError('Unknown pulse potential boundary')
    if discharge_loaded and not charge_depth:raise ValueError('Loaded pulse response requires causal charge depth')
    with np.load(inputs/(cell+'.npz')) as a:edges=a['edges']
    origin=metadata['references'][0]['absolute_day'];n=len(edges)-1
    if n > np.iinfo(np.int32).max:raise ValueError('Pulse time rows exceed stored int32 capacity')
    vcount=int(np.ceil(6/voltage_step));tcount=int(np.ceil(2/thermal_step))
    dcount=int(np.ceil(50/depth_step)) if charge_depth else 1
    rcount=int(np.ceil(6/rate_step)) if discharge_loaded else 1
    dimension=4 if discharge_loaded else (3 if charge_depth else 2)
    probes=np.array([[0.,0.],[8.,0.],[15.,80.],[7.,20.],[0.,-100.]])
    if charge_depth:probes=np.r_[np.c_[probes,np.zeros(len(probes))],[[8.,40.,1.],[15.,-100.,2.]]]
    if discharge_loaded:probes=np.r_[np.c_[probes,np.zeros(len(probes))],[[8.,40.,1.,-4.],[15.,-100.,2.,4.]]]
    exact=np.zeros((len(probes),n));parts=[];z=0.;last=float(edges[0]);gap_days=0.;underflow=0.;zero_depth=0.
    unloaded=0.;raw_total=0.;unthresholded=0.
    carry=(0,0.,0.,0.);last_depth=0.

    def add(t,current,voltage,temperature,depth=None):
        nonlocal z,last,underflow,zero_depth,last_depth,unloaded,raw_total,unthresholded
        t=np.asarray(t);lo=max(float(t[0]),last);hi=min(float(t[-1]),float(edges[-1]))
        if hi<=lo:return
        cuts=np.unique(np.r_[lo,t[(t>lo)&(t<hi)],edges[(edges>lo)&(edges<hi)],hi])
        source=np.searchsorted(t,cuts[1:],side='left');row=np.searchsorted(edges,cuts[:-1],side='right')-1
        weight,z=held_filter(np.diff(cuts)*86400,np.asarray(current)[source],tau,z)
        unthresholded+=float(weight.sum())/(3600*3.25*3250)
        weight=threshold_weight(weight,np.diff(cuts)*86400,tau,threshold_a)
        weight/=3600*3.25*3250
        raw_total+=float(weight.sum())
        # Moment products of subnormal relaxation tails underflow before the
        # weights themselves. Account for them explicitly; this is not a
        # calibrated threshold, thermal loss, or deletion of material stock.
        keep=weight>=1e-280;underflow+=float(weight[~keep].sum())
        if discharge_loaded:
            loaded=np.asarray(current)[source]<-.01
            unloaded+=float(weight[keep & ~loaded].sum());keep&=loaded
        if charge_depth:
            sampled_depth=np.asarray(depth)[source]
            zero_depth+=float(weight[keep & (sampled_depth<=0)].sum())
            keep&=sampled_depth>0
        row=row[keep];weight=weight[keep];source=source[keep]
        features=np.c_[np.asarray(voltage)[source]-3.7,1-298.15/(np.asarray(temperature)[source]+273.15)]
        vi=np.floor((features[:,0]+4.7)/voltage_step).astype(np.int64)
        ti=np.floor((features[:,1]+1)/thermal_step).astype(np.int64)
        if np.any(vi<0)|np.any(vi>=vcount)|np.any(ti<0)|np.any(ti>=tcount):raise ValueError('Pulse quadrature range exceeded')
        coordinates=[row,vi,ti];radices=[n,vcount,tcount]
        centers=np.c_[(vi+.5)*voltage_step-4.7,(ti+.5)*thermal_step-1]
        if charge_depth:
            log_depth=np.log(np.asarray(depth)[source]/3.25)
            di=np.floor((log_depth+40)/depth_step).astype(np.int64)
            if np.any(di<0)|np.any(di>=dcount):raise ValueError('Pulse depth range exceeded; no clipping')
            coordinates.append(di);radices.append(dcount)
            features=np.c_[features,log_depth];centers=np.c_[centers,(di+.5)*depth_step-40]
        if discharge_loaded:
            rate=np.log((1+abs(np.asarray(current)[source])/3.25)/1.5)
            ri=np.floor((rate+1)/rate_step).astype(np.int64)
            if np.any(ri<0)|np.any(ri>=rcount):raise ValueError('Pulse current range exceeded; no clipping')
            coordinates.append(ri);radices.append(rcount)
            features=np.c_[features,rate];centers=np.c_[centers,(ri+.5)*rate_step-1]
        packed=bin_keys(coordinates,radices)
        key,group=np.unique(packed,return_inverse=True)
        # Accumulate moments about the bin center. Tiny late-rest weights must
        # not suffer catastrophic cancellation of E[v^2]-E[v]^2.
        centered=features-centers
        products=[centered[:,i]**2 for i in range(dimension)]+[centered[:,i]*centered[:,j] for i in range(dimension) for j in range(i+1,dimension)]
        moments=np.vstack([np.bincount(group,weights=weight*y,minlength=len(key)) for y in [np.ones(len(row)),*centered.T,*products]])
        parts.append((key,moments))
        for j,p in enumerate(probes):exact[j]+=np.bincount(row,weights=weight*np.exp(features@p),minlength=n)
        last=hi
        if charge_depth:last_depth=float(np.asarray(depth)[np.searchsorted(t,hi,side='left')])

    def fill_gaps(until):
        nonlocal gap_days
        until=min(until,float(edges[-1]))
        if until<=last:return
        for gap in case['gaps']:
            if gap['end']<=last or gap['start']>=until:continue
            lo=max(last,gap['start']);hi=min(until,gap['end'])
            if lo>last+2e-8:raise ValueError('Unspecified current gap')
            gap_days+=hi-lo
            add([lo,hi],[0.,0.],[gap['voltage_v']]*2,[gap['temperature_c']]*2,[last_depth]*2)
        if until>last+2e-8:raise ValueError('Unspecified source gap')

    with h5py.File(metadata['source']) as source:
        for record in sorted(source['info'][:],key=lambda r:(float(r['startdatetime']),int(r['idtest']))):
            group=source['tests'][f"test_{int(record['idtest']):04}"]
            t=float(record['startdatetime'])-origin+group['test_time'][:].astype(float)/86400
            if t[0]>edges[-1]:break
            depth=None
            if charge_depth:
                q,_,_=counter_throughput(group['chargecap'][:])
                depth,carry=completed_charge(q,group['current'][:],carry)
            keep=np.r_[True,np.diff(np.maximum.accumulate(t))>0]
            t=t[keep];current=group['current'][:].astype(float)[keep];v=group['voltage'][:].astype(float)[keep];temperature=group['temperature'][:].astype(float)[keep]
            if charge_depth:depth=depth[keep]
            missing=(temperature<=-273.15)|~np.isfinite(temperature)
            if missing.any():
                nominal=metadata['condition'].get('temperature_c')
                if nominal is None:raise ValueError('Missing temperature boundary')
                temperature[missing]=nominal
            if not np.isfinite(current+v).all():raise ValueError('Invalid source current/voltage')
            if potential=='fresh-ohmic':
                # Signed I follows the source: positive charge. Remove only
                # independently characterized fresh series IR, not fitted age
                # polarization or an invented OCV/cell-specific lifetime law.
                v=remove_fresh_series_drop(v,current,temperature,electrical['cells'][cell]['r_25_ohm'],electrical['theta_r'])
            fill_gaps(float(t[0]));add(t,current,v,temperature,depth)
            if charge_depth and last==float(t[-1]):
                last_depth=carry[1]-carry[2] if carry[0]==1 else carry[3]
    fill_gaps(float(edges[-1]))
    packed=np.concatenate([p[0] for p in parts]);moments=np.concatenate([p[1] for p in parts],axis=1)
    key,group=np.unique(packed,return_inverse=True)
    totals=np.array([np.bincount(group,weights=m,minlength=len(key)) for m in moments]);weight=totals[0]
    mean=(totals[1:1+dimension]/weight).T
    products=[mean[:,i]**2 for i in range(dimension)]+[mean[:,i]*mean[:,j] for i in range(dimension) for j in range(i+1,dimension)]
    covariance=(totals[1+dimension:]/weight-np.asarray(products)).T
    vdkey=key//rcount;vtkey=vdkey//dcount
    centers=np.c_[((vtkey//tcount)%vcount+.5)*voltage_step-4.7,(vtkey%tcount+.5)*thermal_step-1]
    if charge_depth:centers=np.c_[centers,(vdkey%dcount+.5)*depth_step-40]
    if discharge_loaded:centers=np.c_[centers,(key%rcount+.5)*rate_step-1]
    mean+=centers
    joint=dict(row=(key//(vcount*tcount*dcount*rcount)).astype(np.int32),weight=weight,mean=mean.astype(np.float32),covariance=covariance.astype(np.float32))
    checks=[dict(coefficients=p.tolist(),relative_l1=float(abs(exposure(joint,p,n)-exact[j]).sum()/max(exact[j].sum(),1e-30))) for j,p in enumerate(probes)]
    ledger_error=abs(raw_total-(float(weight.sum())+underflow+zero_depth+unloaded))
    if ledger_error>1e-12*max(1.,raw_total):raise ValueError('Pulse selection exposure ledger mismatch')
    output.mkdir(parents=True,exist_ok=True);np.savez_compressed(output/(cell+'.npz'),**joint)
    save(output/(cell+'.json'),dict(cell=cell,input_sha256=digest(inputs/(cell+'.npz')),raw_sha256=metadata['source_sha256'],electrical_sha256=digest(electrical_path),source_sha256=SOURCE_IDENTITIES['ncr_pulse_exposure.py'],causal_source_sha256=SOURCE_IDENTITIES['causal_excursion.py'],potential_law=potential,charge_depth=charge_depth,depth_step=depth_step if charge_depth else None,discharge_loaded=discharge_loaded,current_step=rate_step if discharge_loaded else None,raw_total_exposure=raw_total,selection_ledger_error=ledger_error,non_discharge_exposure=unloaded,zero_depth_exposure=zero_depth,clock=clock,threshold_a=threshold_a,unthresholded_exposure=unthresholded,threshold_scope="Declared constitutive threshold, not a thermal sink or numerical tolerance",tau_s=tau,initial_filter_a=0.,gap_current_a=0.,gap_days=gap_days,entries=len(weight),voltage_step=voltage_step,thermal_step=thermal_step,probes=checks,total_exposure=float(weight.sum()),underflow_tail_exposure=underflow,scope='Research load-memory proxy; measured current, no capacity target or protocol coefficient; original clocks; gap current assumed zero, initial filter relaxed; fresh-ohmic removes fresh series IR only; causal depth uses past charge; loaded variant uses only actual discharge and shares existing current exponent, relaxation memory continues in gaps'))
    print(cell,len(weight),'exposure',weight.sum(),'probe L1',max(c['relative_l1'] for c in checks),flush=True)


def attach(case,folder,inputs,electrical=None):
    cell=case['cell'];metadata=json.loads((folder/(cell+'.json')).read_text())
    if metadata['input_sha256']!=digest(inputs/(cell+'.npz')):raise ValueError('Pulse/input grid mismatch')
    if electrical is not None:
        clock=metadata.get('clock','reference-transport')
        if clock not in ('reference-transport','fast-polarization'):raise ValueError('Unknown pulse clock')
        expected=electrical['reference_tau_25_s'] if clock=='reference-transport' else electrical['common']['fast_tau_s']
        if metadata['tau_s']!=expected:raise ValueError('Pulse/fresh clock mismatch')
    with np.load(folder/(cell+'.npz')) as a:case['pulse_joint']={k:a[k] for k in a.files}
    case['pulse_metadata']=metadata
    return case


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path)
    for name in ('inputs','electrical'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--cells',nargs='+',required=True);p.add_argument('--voltage-step',type=float,default=.025);p.add_argument('--thermal-step',type=float,default=.001);p.add_argument('--potential',choices=('terminal','fresh-ohmic'),default='terminal')
    p.add_argument('--charge-depth',action='store_true');p.add_argument('--depth-step',type=float,default=.25)
    p.add_argument('--discharge-loaded',action='store_true');p.add_argument('--rate-step',type=float,default=.1)
    p.add_argument('--clock',choices=('reference-transport','fast-polarization'),default='reference-transport');p.add_argument('--threshold-a',type=float,default=0.)
    args=p.parse_args()
    for cell in args.cells:
        if not (args.output/(cell+'.json')).exists():prepare(cell,args.inputs,args.output,args.electrical,args.voltage_step,args.thermal_step,args.potential,args.charge_depth,args.depth_step,args.discharge_loaded,args.rate_step,args.clock,args.threshold_a)
