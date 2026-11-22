"""Finite differences with a nonvanishing step at parameter bounds.

Relative-only differences can fall below integration error when a fitted
coefficient approaches zero. Use an absolute floor in parameter coordinates;
the floor is numerical differentiation precision, not a physical constraint.
"""
import numpy as np


def jacobian(function, lower, upper, relative_step=1e-4, central=False, *, base_value=None):
    lower, upper = np.asarray(lower), np.asarray(upper)

    def evaluate(x):
        x = np.asarray(x, dtype=float)
        # A forked column evaluator can reuse the parent's identical base.
        base = np.asarray(function(x) if base_value is None else base_value)
        columns = []
        for j in range(len(x)):
            step = relative_step * max(1., abs(x[j]))
            if central and min(upper[j]-x[j], x[j]-lower[j]) >= step:
                plus=x.copy();minus=x.copy()
                plus[j]+=step;minus[j]-=step
                columns.append((np.asarray(function(plus))-np.asarray(function(minus)))/(2*step))
                continue
            if central:
                room=max(upper[j]-x[j],x[j]-lower[j])
                if room<=0:raise ValueError('Fixed parameters must be excluded from the Jacobian')
                delta=min(step,room/2)*(1 if upper[j]-x[j]>=x[j]-lower[j] else -1)
                once=x.copy();twice=x.copy()
                once[j]+=delta;twice[j]+=2*delta
                columns.append((-3*base+4*np.asarray(function(once))-np.asarray(function(twice)))/(2*delta))
                continue
            if upper[j] - x[j] >= step:
                delta = step
            elif x[j] - lower[j] >= step:
                delta = -step
            else:
                delta = (upper[j] - x[j] if upper[j] - x[j] >= x[j] - lower[j]
                         else lower[j] - x[j])
            if delta == 0:
                raise ValueError('Fixed parameters must be excluded from the Jacobian')
            shifted = x.copy()
            shifted[j] += delta
            columns.append((np.asarray(function(shifted)) - base) / delta)
        return np.column_stack(columns)

    return evaluate
