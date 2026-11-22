"""Two-process finite differences with inherited read-only experiment arrays.

Only the optimization derivative is parallel. Workers inherit a snapshot of
the callback and its input arrays; their mutable caches die with the pool.
No objectives, GUI updates or best-profile writes run in workers.
"""
import multiprocessing as mp
import os

import numpy as np

from .bounded_difference import jacobian

_context = None


def _column(index):
    function,x,base,lower,upper,step,central=_context
    def scalar(value):
        point=x.copy();point[index]=value[0]
        return function(point)
    return jacobian(scalar,[lower[index]],[upper[index]],step,central,
                    base_value=base)([x[index]])[:,0]


def evaluate(function,x,lower,upper,*,workers=1,relative_step=1e-5,central=True):
    """Same column order and arithmetic as the serial bounded derivative."""
    global _context
    if workers==1:
        return jacobian(function,lower,upper,relative_step,central)(x)
    if workers!=2:
        raise ValueError('Only one or two derivative workers are qualified')
    if os.environ.get('OPENBLAS_NUM_THREADS')!='1':
        raise ValueError('Forked derivatives require OPENBLAS_NUM_THREADS=1 before Python starts')
    if 'fork' not in mp.get_all_start_methods() or _context is not None:
        raise ValueError('Non-nested fork context required')
    x=np.asarray(x,dtype=float);lower=np.asarray(lower);upper=np.asarray(upper)
    base=np.asarray(function(x))
    _context=(function,x,base,lower,upper,relative_step,central)
    try:
        with mp.get_context('fork').Pool(workers) as pool:
            columns=pool.map(_column,range(len(x)),chunksize=1)
        return np.column_stack(columns)
    finally:
        _context=None
