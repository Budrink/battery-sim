"""Invert one model observable as a search coordinate, without changing the loss.

The observable is a free optimization coordinate, not a fitted output offset or
an imposed measurement. Every trial is converted back to bounded physical
coefficients and evaluated by the original model. This follows narrow curved
parameter valleys which linear steps in the original coefficients can miss.
"""
from collections import OrderedDict

import numpy as np
from scipy.optimize import brentq


class CoordinateDomainError(ValueError):
    """Requested observable cannot be resolved inside the coefficient bounds."""


class ImplicitCoordinate:
    def __init__(self, anchor, start, lower, upper, axis, observable_bounds,
                 domain_exceptions=(), accuracy=3e-6):
        self.anchor=anchor
        self.lower=np.asarray(lower,dtype=float).copy()
        self.upper=np.asarray(upper,dtype=float).copy()
        self.axis=int(axis)
        self.domain_exceptions=tuple(domain_exceptions)
        self.accuracy=float(accuracy)
        self.last=np.asarray(start,dtype=float).copy()
        self.cache=OrderedDict()
        self.search_lower=self.lower.copy();self.search_upper=self.upper.copy()
        self.search_lower[axis],self.search_upper[axis]=observable_bounds
        if (self.lower.shape!=self.last.shape or self.upper.shape!=self.last.shape
                or np.any(self.upper<=self.lower) or not np.isfinite(self.upper-self.lower).all()
                or np.any(self.last<self.lower) or np.any(self.last>self.upper)
                or not self.search_lower[axis]<self.search_upper[axis] or accuracy<=0):
            raise ValueError('Finite ordered bounds and an admissible starting point required')
        self.start=self.encode(self.last)

    def encode(self, physical):
        point=np.asarray(physical,dtype=float).copy()
        coordinate=point.copy();coordinate[self.axis]=float(self.anchor(point))
        if (not np.isfinite(coordinate).all() or np.any(coordinate<self.search_lower)
                or np.any(coordinate>self.search_upper)):
            raise CoordinateDomainError('Initial observable outside declared search range')
        self._remember(coordinate,point)
        return coordinate

    def _remember(self, coordinate, physical):
        self.cache[tuple(coordinate)]=physical.copy()
        self.cache.move_to_end(tuple(coordinate))
        # A full central Jacobian reuses the same coefficient probes across
        # every experiment block. Retain those small vectors, never histories.
        if len(self.cache)>256:self.cache.popitem(last=False)

    def decode(self, coordinate):
        coordinate=np.asarray(coordinate,dtype=float)
        if tuple(coordinate) in self.cache:return self.cache[tuple(coordinate)].copy()
        if (not np.isfinite(coordinate).all() or np.any(coordinate<self.search_lower)
                or np.any(coordinate>self.search_upper)):
            raise CoordinateDomainError('Search coordinate outside bounds')
        point=coordinate.copy();target=float(point[self.axis]);samples={}
        def value(coefficient):
            coefficient=float(coefficient)
            if coefficient not in samples:
                point[self.axis]=coefficient
                measured=float(self.anchor(point))
                if not np.isfinite(measured):raise ValueError('Nonfinite physical observable')
                samples[coefficient]=measured-target
            return samples[coefficient]
        lo,hi=self.lower[self.axis],self.upper[self.axis]
        center=float(self.last[self.axis]);width=1e-5*max(1.,abs(center));root=None
        tried=set()
        for expansion in range(24):
            probes=(center,) if expansion==0 else (max(lo,center-width),min(hi,center+width))
            for probe in probes:
                if probe in tried:continue
                tried.add(probe)
                try:error=value(probe)
                except self.domain_exceptions:continue
                if abs(error)<=self.accuracy*.01:root=probe;break
            if root is not None:break
            ordered=sorted(samples)
            brackets=[(a,b) for a,b in zip(ordered,ordered[1:]) if samples[a]*samples[b]<0]
            if brackets:
                a,b=min(brackets,key=lambda pair:abs((pair[0]+pair[1])/2-center))
                try:root=brentq(value,a,b,xtol=2e-14,rtol=8*np.finfo(float).eps,maxiter=100)
                except self.domain_exceptions as error:
                    raise CoordinateDomainError('Physical domain interrupted observable inversion') from error
                break
            if lo in tried and hi in tried:break
            width*=2
        if root is None:raise CoordinateDomainError('No local bounded inverse for requested observable')
        point[self.axis]=root
        if abs(value(root))>self.accuracy:
            raise CoordinateDomainError('Observable inverse exceeds numerical accuracy')
        self.last=point.copy();self._remember(coordinate,point)
        return point.copy()

    def transform_jacobian(self, physical_matrix, anchor_gradient):
        matrix=np.asarray(physical_matrix,dtype=float)
        gradient=np.asarray(anchor_gradient,dtype=float)
        derivative=float(gradient[self.axis])
        if not np.isfinite(gradient).all() or abs(derivative)<1e-10:
            raise CoordinateDomainError('Observable is not locally invertible')
        # Implicit function theorem: db/dx=-m_x/m_b, db/dm=1/m_b.
        column=matrix[:,self.axis]/derivative
        result=matrix-column[:,None]*gradient[None,:]
        result[:,self.axis]=column
        return result
