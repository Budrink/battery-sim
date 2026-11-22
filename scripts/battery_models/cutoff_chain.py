"""Local derivatives of physical cutoff, never a replacement objective.

Rebuild at every optimizer Jacobian. The optimizer must still evaluate its
actual residual with the physical event solver at every proposed point.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class CutoffTangent:
    centers: np.ndarray
    values: np.ndarray
    slopes: np.ndarray

    @classmethod
    def build(cls, coordinates, evaluate, relative_step=1e-4, second_order=False):
        centers=np.asarray(coordinates,dtype=float).copy()
        values=[];slopes=[]
        for index,point in enumerate(centers):
            value=evaluate(index,point);gradient=[]
            for axis in range(len(point)):
                step=relative_step*max(1.,abs(point[axis]))
                shifted=point.copy();shifted[axis]+=step
                once=evaluate(index,shifted)
                if second_order:
                    shifted[axis]+=step
                    gradient.append((-3*value+4*once-evaluate(index,shifted))/(2*step))
                else:
                    gradient.append((once-value)/step)
            values.append(value);slopes.append(gradient)
        return cls(centers,np.asarray(values),np.asarray(slopes))

    def apply(self,coordinates):
        return self.values+np.sum(self.slopes*(coordinates-self.centers),axis=1)
