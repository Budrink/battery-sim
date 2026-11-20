"""Slow reversible accessibility of surviving material.

The fractional occupancy X is separate from irreversible damage D. Relaxing X
does not modify D, total stored charge, or energy. Capacity effects are an
offline observation hypothesis until a voltage/transport model is qualified.
"""
import math


def advance(blocked_fraction, loading_rate, recovery_rate, duration):
    """Exact constant-rate X'=loading*(1-X)-recovery*X, in any consistent units."""
    if not all(math.isfinite(v) for v in (blocked_fraction,loading_rate,recovery_rate,duration)):
        raise ValueError('Finite accessibility state/rates required')
    if not 0<=blocked_fraction<=1 or min(loading_rate,recovery_rate,duration)<0:
        raise ValueError('Bounded occupancy and nonnegative rates required')
    total=loading_rate+recovery_rate
    if total==0 or duration==0:
        return blocked_fraction
    gain=-math.expm1(-total*duration)
    return blocked_fraction*(1-gain)+(loading_rate/total)*gain


def partition(total_stock,damage,blocked_fraction):
    """Destroyed, temporarily inaccessible and accessible stock; exact sum.

    This is a material partition, not a SOC or stored-energy update.
    """
    if not all(math.isfinite(v) for v in (total_stock,damage,blocked_fraction)):
        raise ValueError('Finite stock required')
    if total_stock<0 or not 0<=damage<=1 or not 0<=blocked_fraction<=1:
        raise ValueError('Physical stock bounds required')
    healthy=total_stock*(1-damage)
    return total_stock*damage,healthy*blocked_fraction,healthy*(1-blocked_fraction)


def history(initial_fraction,loading_rates,recovery_rates,durations):
    """Same exact recurrence as advance(), solved as a bidiagonal system."""
    import numpy as np
    from scipy.linalg import solve_banded
    loading,recovery,dt=np.broadcast_arrays(np.asarray(loading_rates,dtype=float),
                                           np.asarray(recovery_rates,dtype=float),
                                           np.asarray(durations,dtype=float))
    if loading.ndim!=1 or not all(np.isfinite(v).all() for v in (loading,recovery,dt)):
        raise ValueError('Finite one-dimensional rate histories required')
    if not math.isfinite(initial_fraction) or not 0<=initial_fraction<=1 or any(np.any(v<0) for v in (loading,recovery,dt)):
        raise ValueError('Physical occupancy and nonnegative input required')
    total=loading+recovery;gain=-np.expm1(-total*dt)
    target=np.divide(loading,total,out=np.zeros_like(total),where=total>0)
    matrix=np.zeros((2,len(dt)+1));matrix[0]=1.;matrix[1,:-1]=-np.exp(-total*dt)
    return solve_banded((1,0),matrix,np.r_[initial_fraction,target*gain],check_finite=True)
