"""Nonnegative thresholded exposure of an exponentially relaxing load.

This is a damage proxy, not electrical energy. The threshold is a declared
constitutive hypothesis; zero reproduces the unthresholded squared exposure.
"""
import math
import numpy as np


def _remainder(x, order):
    # Nonnegative integral remainders. Direct subtraction loses the leading
    # x^2/x^3 terms at short intervals and near the threshold crossing.
    small=x<.1
    result=np.empty_like(x)
    large=x[~small]
    result[~small]=(np.expm1(large)-large if order==2 else
                   .5*np.expm1(2*large)-2*np.expm1(large)+large)
    z=x[small];value=np.zeros_like(z)
    for n in range(12,order-1,-1):
        coefficient=(1. if order==2 else 2.**(n-1)-2.)/math.factorial(n)
        value=value*z+coefficient
    result[small]=value*z**order
    return result


def threshold_weight(squared_weight, dt, tau, threshold):
    """Exact held-interval integral of max(|I-z(t)|-threshold,0)^2.

    squared_weight already integrates |I-z(t)|^2 with z'= (I-z)/tau.
    Work backward from the final positive excess so every summand is
    nonnegative; the crossing is handled analytically, with no time substeps.
    """
    weight=np.asarray(squared_weight,dtype=float);dt=np.asarray(dt,dtype=float)
    if weight.shape!=dt.shape or weight.ndim!=1 or tau<=0 or threshold<0 or not np.isfinite(tau+threshold) or np.any(dt<=0) or np.any(weight<0) or not np.isfinite(weight+dt).all():
        raise ValueError('Invalid threshold exposure')
    if threshold==0:return weight.copy()
    amplitude=np.sqrt(weight/(tau/2*(-np.expm1(-2*dt/tau))))
    active=amplitude>threshold;result=np.zeros_like(weight)
    y=np.log1p((amplitude[active]-threshold)/threshold)
    x=np.minimum(dt[active]/tau,y)
    end=threshold*np.expm1(y-x);base=end+threshold
    result[active]=tau*(end**2*x+2*end*base*_remainder(x,2)+base**2*_remainder(x,3))
    if not np.isfinite(result).all() or np.any(result<0) or np.any(result>weight*(1+2e-12)):
        raise ValueError('Threshold exposure failed its nonnegative bound')
    return result
