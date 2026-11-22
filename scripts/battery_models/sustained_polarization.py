"""Exact held-input polarization memory and its squared exposure.

Research forcing candidate, not heat or lost charge. z'=I/Q-z/tau(T)
uses independently characterized fresh Q/tau. The integral of z² is a
concentration-imbalance proxy; it is NOT a measured chemical stock.
"""
import math
import numpy as np
from scipy.linalg import solve_banded


def held(dt,current,tau,capacity_ah,initial=0.):
    dt,current,tau=np.broadcast_arrays(np.asarray(dt,dtype=float),
        np.asarray(current,dtype=float),np.asarray(tau,dtype=float))
    if dt.ndim!=1 or np.any(dt<=0) or np.any(tau<=0) or capacity_ah<=0 or not np.isfinite(capacity_ah+initial) or not np.isfinite(dt+current+tau).all():
        raise ValueError('Finite positive time/transport/capacity required')
    if not len(dt):return np.empty(0),float(initial)
    x=dt/tau;decay=np.exp(-x);one=-np.expm1(-x)
    target=current*tau/(3600*capacity_ah)
    rhs=target*one;rhs[0]+=decay[0]*initial
    matrix=np.zeros((2,len(dt)));matrix[0]=1.;matrix[1,:-1]=-decay[1:]
    end=solve_banded((1,0),matrix,rhs,overwrite_ab=True,overwrite_b=True,check_finite=False)
    start=np.r_[initial,end[:-1]]
    # Gram matrix of exp(-t/tau) and1-exp(-t/tau). Complete the
    # square to preserve positivity even when charge/discharge signs change.
    a=-np.expm1(-2*x)/(2*x);b=one*one/x
    c=np.empty_like(x);small=x<.1;v=x[small];series=np.zeros_like(v)
    for order in range(14,1,-1):
        series=series*v+(-1.)**order*(2.**order-2)/math.factorial(order+1)
    c[small]=v*v*series
    c[~small]=1-2*one[~small]/x[~small]+a[~small]
    remainder=c-b*b/(4*a)
    if np.any(remainder<0):raise ValueError('Polarization integral lost positivity')
    weight=dt*(a*(start+b*target/(2*a))**2+remainder*target**2)
    if not np.isfinite(weight).all() or np.any(weight<0):raise ValueError('Invalid squared polarization exposure')
    return weight,float(end[-1])
