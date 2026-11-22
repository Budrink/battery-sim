"""Reject unsupported physical trial points without altering solver states.

Only declared domain exceptions are caught. An invalid initial point, a
numerical failure, or an invalid derivative probe remains an explicit error.
"""
import numpy as np


class AdmissibleResidual:
    def __init__(self,evaluate,exceptions,on_reject):
        self.evaluate=evaluate;self.exceptions=exceptions;self.on_reject=on_reject
        self.shape=None;self.penalty=1e6

    def __call__(self,parameters):
        try:
            residual=np.asarray(self.evaluate(parameters),dtype=float)
        except self.exceptions as error:
            if self.shape is None:raise
            self.on_reject(np.asarray(parameters).copy(),error)
            return np.full(self.shape,self.penalty)
        if residual.ndim!=1 or not np.isfinite(residual).all():raise ValueError('Invalid physical objective residual')
        if self.shape is not None and residual.shape!=self.shape:raise ValueError('Physical objective shape changed')
        self.shape=residual.shape
        # A rejected point must remain worse than every evaluated valid point.
        self.penalty=max(self.penalty,10*np.linalg.norm(residual))
        return residual
