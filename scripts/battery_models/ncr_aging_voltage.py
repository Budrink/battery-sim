"""First-repeat CC/rest voltage constraints for the aging observation.

Uses exact sampled times and voltages. No second-repeat observation is used.
The inherited two-volume circuit is observed at steady CC and settled fast-RC
rest samples, avoiding the instrument switch. Numerical domain extension is
optimizer-only; violations are penalized and must be reported after freezing.
"""
import json
from pathlib import Path

import h5py
import numpy as np

from .charge_diffusion import potential, EPS
from .ncr_frozen_campaign import POLICY
from .sources import save


def prepare(case):
    role=next(r['role'] for r in json.loads(POLICY.read_text())['files'] if r['physical_cell']==case['cell'])
    if role=='final_validation':raise ValueError('Sealed cell')
    metadata=json.loads((Path(case['source'])/'metadata.json').read_text())
    tests={t['test']:t for t in metadata['tests']};rows=[];refused=[]
    with h5py.File(metadata['source']) as f:
        for index, row in enumerate(case['observations']['rows']):
            if row['repeat']!=0:continue
            group=f['tests'][f"test_{row['test']:04}"];r=tests[row['test']]['capacity_repeats'][0]
            t=group['test_time'][:].astype(float);v=group['voltage'][:].astype(float);i=group['current'][:].astype(float)
            duration=r['end_s']-r['start_s'];after=np.flatnonzero(t>r['end_s'])
            rest_end=after[0] if len(after) else len(t)
            while rest_end<len(t) and abs(i[rest_end])<.01:rest_end+=1
            if rest_end==0 or t[rest_end-1]-r['end_s']<1200:
                refused.append(dict(test=row['test'],reason='Post-discharge rest shorter than1200s'));continue
            desired=np.r_[duration*np.array([.1,.3,.5,.7,.9,.97]),duration+np.array([30.,120.,600.,1100.])]+r['start_s']
            selected=np.searchsorted(t,desired)
            rows.append(dict(index=index,test=row['test'],duration_s=duration,time_s=(t[selected]-r['start_s']).tolist(),voltage_v=v[selected].tolist()))
    return dict(rows=rows,refused=refused,scope='First repeat only; sampled actual time; CC approximation qualified by existing observation adapter')


def residual(observation,case,prediction,common,voltage_scale=.06,precutoff_only=False):
    if not np.isfinite(voltage_scale) or voltage_scale<=0:raise ValueError('Positive voltage residual scale required')
    rows=observation['rows']
    if not rows:return np.array([]),dict(max_domain_violation=0.,rmse_v=None)
    index=np.array([r['index'] for r in rows]);t=np.array([r['time_s'] for r in rows]);dur=np.array([r['duration_s'] for r in rows])[:,None]
    actual=np.array([r['voltage_v'] for r in rows]);on=np.minimum(t,dur);off=np.maximum(t-dur,0.)
    q=prediction['parameters'][index,0,None];tau=np.exp(prediction['parameters'][index,1,None]);r0=np.exp(prediction['parameters'][index,2,None])
    current=np.array([case['observations']['rows'][j]['current_a'] for j in index])[:,None];z=case['initial_soc'][index,None];fraction=common['surface_fraction']
    mean=z+current*on/(3600*q);delta=current*tau/(3600*q*fraction)*(-np.expm1(-on/tau))*np.exp(-off/tau)
    surface=mean+(1-fraction)*delta;bulk=mean-fraction*delta
    # Same explicit optimizer-only extension as ncr_diffusion_fit.predict.
    clipped=np.clip(surface,0.,1.);ocv=common['ocv_parameters']
    slope=ocv[1]+ocv[2]/(clipped+EPS)+ocv[3]/(1-clipped+EPS)
    volts=potential(clipped,ocv)+(surface-clipped)*slope+(t<=dur)*current*r0+current*common['fast_r_ohm']*(-np.expm1(-on/3.))*np.exp(-off/3.)
    violation=np.r_[np.minimum(surface,0.).ravel(),np.maximum(surface-1,0.).ravel(),np.minimum(bulk,0.).ravel(),np.maximum(bulk-1,0.).ravel()]
    error=volts-actual
    if precutoff_only:
        # Fixed source window, independent of parameters: ten to ninety percent
        # of the measured CC duration. Do not force a capacity-to-own-cutoff
        # model through the experimental stop/rest after its own stop event.
        early=np.r_[np.minimum(surface[:,:5],0.).ravel(),np.maximum(surface[:,:5]-1,0.).ravel(),np.minimum(bulk[:,:5],0.).ravel(),np.maximum(bulk[:,:5]-1,0.).ravel()]
        pieces=np.r_[error[:,:5].ravel()/voltage_scale/np.sqrt(len(rows)*5),1000*early/np.sqrt(len(early))]
    else:
        pieces=np.r_[error[:,:6].ravel()/voltage_scale/np.sqrt(len(rows)*6),error[:,6:].ravel()/voltage_scale/np.sqrt(len(rows)*4),1000*violation/np.sqrt(len(violation))]
    return pieces,dict(precutoff_voltage_rmse_v=float(np.sqrt(np.mean(error[:,:5]**2))),max_domain_violation=float(max(abs(violation))),rmse_v=float(np.sqrt(np.mean(error**2))),loaded_rmse_v=float(np.sqrt(np.mean(error[:,:6]**2))),rest_rmse_v=float(np.sqrt(np.mean(error[:,6:]**2))))
