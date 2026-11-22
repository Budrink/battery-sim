"""Evaluate the retained HG2 conditional capacity mixture.

The inputs are already calculated retention predictions from the separately
retained HG2 prior and finite-stock response. This is not a charge transfer,
heat source, microscopic inventory or replacement for native dynamics.
"""
import numpy as np


def retention(prior, stock, family, weights, *, known_regime=True):
    prior=np.asarray(prior,dtype=float);stock=np.asarray(stock,dtype=float)
    if prior.shape != stock.shape or not np.isfinite(prior).all() or not np.isfinite(stock).all():
        raise ValueError('Finite, shape-matched retention predictions required')
    if family not in weights:
        raise ValueError('Unknown input family')
    weight=float(weights[family]) if known_regime else 0.
    if not np.isfinite(weight) or not 0.<=weight<=1.:
        raise ValueError('Mixture weight must be between zero and one')
    return (1.-weight)*prior+weight*stock
