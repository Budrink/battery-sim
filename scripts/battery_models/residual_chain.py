"""Block derivatives for variable-length observation residuals.

Only Jacobian evaluation uses these local tangents. Trial acceptance must
evaluate the original observation solver, including its finite-stock checks.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class ResidualTangent:
    centers: np.ndarray
    values: list
    slopes: list

    @classmethod
    def build(cls, coordinates, evaluate, relative_step=1e-5):
        centers=np.asarray(coordinates,dtype=float).copy()
        values=[];slopes=[]
        for index,point in enumerate(centers):
            value=np.asarray(evaluate(index,point),dtype=float)
            if value.ndim!=1 or not np.isfinite(value).all():
                raise ValueError('Finite vector residual required')
            gradient=[]
            for axis in range(len(point)):
                h=relative_step*max(1.,abs(point[axis]))
                shifted=point.copy();shifted[axis]+=h
                once=np.asarray(evaluate(index,shifted),dtype=float)
                shifted[axis]+=h
                twice=np.asarray(evaluate(index,shifted),dtype=float)
                if once.shape!=value.shape or twice.shape!=value.shape:
                    raise ValueError('Residual identity changed under differentiation')
                gradient.append((-3*value+4*once-twice)/(2*h))
            values.append(value);slopes.append(np.asarray(gradient))
        return cls(centers,values,slopes)

    def apply(self,coordinates):
        delta=np.asarray(coordinates)-self.centers
        if delta.shape!=self.centers.shape:raise ValueError('Coordinate identity changed')
        return np.concatenate([value+change@slope for value,change,slope in zip(self.values,delta,self.slopes)])
