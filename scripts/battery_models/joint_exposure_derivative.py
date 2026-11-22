"""Float64 joint-moment arithmetic and its exact parameter derivatives.

Stored moments remain untouched. The legacy float32 arithmetic stays available
for replaying older profiles; this version must be selected explicitly.
"""
import numpy as np


def evaluate(joint, coefficients, n, *, gradient=False):
    c=np.asarray(coefficients,dtype=float)
    mean=joint['mean'];cov=joint['covariance'];dimension=mean.shape[1]
    if len(c)<dimension:c=np.pad(c,(0,dimension-len(c)))
    if len(c)>dimension:
        if np.any(c[dimension:]!=0):raise ValueError('Missing measured forcing dimension')
        c=c[:dimension]
    # Explicit array promotion matters: a numpy float64 scalar multiplied by
    # a float32 array can otherwise leave the intermediate in float32.
    variance=sum(c[k]**2*cov[:,k].astype(float) for k in range(dimension))
    column=dimension
    for i in range(dimension):
        for j in range(i+1,dimension):
            variance+=2*c[i]*c[j]*cov[:,column].astype(float);column+=1
    if np.min(variance,initial=0)<-1e-6:raise ValueError('Joint covariance not positive')
    base=joint['weight']*np.exp(mean@c);factor=1+.5*np.maximum(variance,0.)
    value=np.bincount(joint['row'],weights=base*factor,minlength=n)
    if not gradient:return value
    vc=np.stack([c[k]*cov[:,k].astype(float) for k in range(dimension)],axis=-1)
    column=dimension
    for i in range(dimension):
        for j in range(i+1,dimension):
            vc[:,i]+=c[j]*cov[:,column].astype(float)
            vc[:,j]+=c[i]*cov[:,column].astype(float);column+=1
    derivative=np.stack([
        np.bincount(joint['row'],weights=base*(mean[:,k]*factor+
                    np.where(variance>0,vc[:,k],0.)),minlength=n)
        for k in range(dimension)],axis=-1)
    return value,derivative
