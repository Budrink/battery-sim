"""Past charge excursion available during the following discharge train.

Zero-current gaps retain phase; repeated discharge pulses do not erase the
preceding charge. No future turning point or protocol label is consulted.
"""
import numpy as np


def completed_charge(cumulative,current,carry=(0,0.,0.,0.)):
    phase0,total0,base0,held0=carry
    q=np.asarray(cumulative,dtype=float);current=np.asarray(current,dtype=float)
    dq=np.diff(q,prepend=0.)
    if q.ndim!=1 or q.shape!=current.shape or np.any(dq<0) or not np.isfinite(q+current).all():raise ValueError('Invalid excursion counter')
    if phase0 not in (-1,0,1) or not np.isfinite([total0,base0,held0]).all() or held0<0 or total0<base0:raise ValueError('Invalid excursion carry')
    if not len(q):return q.copy(),carry
    q=q+total0;index=np.arange(len(q))
    direction=np.where(current>.01,1,np.where(current<-.01,-1,0))
    known=np.maximum.accumulate(np.where(direction!=0,index,-1))
    phase=np.where(known>=0,direction[np.maximum(known,0)],phase0)
    previous=np.r_[phase0,phase[:-1]]
    charge_start=(phase==1)&(previous!=1)
    start=np.maximum.accumulate(np.where(charge_start,index,-1))
    before=q-dq
    baseline=np.where(start>=0,before[np.maximum(start,0)],base0)
    discharge_start=(phase==-1)&(previous==1)
    captured=np.maximum.accumulate(np.where(discharge_start,index,-1))
    held=np.where(captured>=0,(before-baseline)[np.maximum(captured,0)],held0)
    depth=np.where(phase==1,q-.5*dq-baseline,held)
    if np.any(depth<0):raise ValueError('Negative causal excursion')
    return depth,(int(phase[-1]),float(q[-1]),float(baseline[-1]),float(held[-1]))
