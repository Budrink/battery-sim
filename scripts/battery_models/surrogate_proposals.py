"""Small-data Bayesian proposals; only real solver scores enter the dataset."""
import numpy as np
from scipy.special import ndtr
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel


def model(x, scores):
    kernel = ConstantKernel(1., (.01, 100.))*Matern(1., (.05, 20.), nu=2.5)
    kernel += WhiteKernel(1e-6, (1e-9, .01))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                  n_restarts_optimizer=1, random_state=421)
    return gp.fit(x, np.log(scores))


def propose(parameters, scores, lower, upper, active, rng, *, metric_scales=None,
            descent=None, radius=1.):
    """Return a bounded coefficient proposal and explicit uncertainty metadata."""
    parameters=np.asarray(parameters);scores=np.asarray(scores)
    lower=np.asarray(lower);upper=np.asarray(upper);active=np.asarray(active)
    if len(parameters)<3 or np.any(scores<=0) or not np.isfinite(scores).all():
        raise ValueError('At least three finite positive physical scores required')
    best=parameters[np.argmin(scores)].copy()
    values=parameters[:,active]
    scale=(np.maximum(np.ptp(values,axis=0),.02*np.maximum(abs(best[active]),1.))
           if metric_scales is None else np.asarray(metric_scales))
    if scale.shape!=(len(active),) or not np.isfinite(scale).all() or np.any(scale<=0):
        raise ValueError('Positive finite search metric required')
    x=(values-best[active])/scale
    gp=model(x,scores)
    _,singular,basis=np.linalg.svd(x-x.mean(axis=0),full_matrices=False)
    rank=max(1,min(6,int(np.sum(singular>1e-8))))
    basis=basis[:rank]
    # Nearby historical directions plus sparse new directions. Bounds constrain
    # proposed coefficients only; there is no clipping of simulated states.
    displacement=rng.normal(size=(640,rank))@basis
    widths=[.04,.12,.3] if metric_scales is None else [.25,.75,1.5]
    displacement*=radius*rng.choice(widths,size=(640,1))
    for row in range(128):
        columns=rng.choice(len(active),size=min(2,len(active)),replace=False)
        displacement[row,columns]+=rng.normal(0,radius*(.08 if metric_scales is None else .4),len(columns))
    if descent is not None:
        direction=np.asarray(descent,dtype=float)
        if direction.shape!=(len(active),) or not np.isfinite(direction).all():
            raise ValueError('Invalid physical descent direction')
        if np.linalg.norm(direction)>0:
            displacement[-32:]=np.geomspace(.1,4.,32)[:,None]*radius*direction/np.linalg.norm(direction)
    candidates=np.tile(best,(len(displacement),1))
    candidates[:,active]=np.clip(best[active]+displacement*scale,lower[active],upper[active])
    cx=(candidates[:,active]-best[active])/scale
    distance=np.min(np.linalg.norm(cx[:,None,:]-x[None,:,:],axis=2),axis=1)
    candidates=candidates[distance>1e-7];cx=cx[distance>1e-7]
    if not len(cx):raise ValueError('No distinct bounded proposal')
    mean,std=gp.predict(cx,return_std=True)
    gain=np.log(min(scores))-mean-.002
    safe=np.maximum(std,1e-15);z=gain/safe
    improvement=gain*ndtr(z)+safe*np.exp(-.5*z*z)/np.sqrt(2*np.pi)
    index=int(np.argmax(improvement))
    return candidates[index],dict(predicted_score=float(np.exp(mean[index])),
        log_score_std=float(std[index]),expected_log_improvement=float(improvement[index]),
        kernel=str(gp.kernel_),training_points=len(scores),history_rank=rank,
        sensitivity_metric=metric_scales is not None,trust_radius=float(radius),
        scope='Surrogate proposal only; actual full physical replay required')


def leave_one_out(parameters,scores,active,metric_scales=None):
    values=np.asarray(parameters)[:,active];scores=np.asarray(scores)
    scale=(np.maximum(np.ptp(values,axis=0),.02*np.maximum(abs(np.median(values,axis=0)),1.))
           if metric_scales is None else np.asarray(metric_scales))
    x=(values-values.mean(axis=0))/scale;predicted=[]
    for i in range(len(x)):
        mask=np.arange(len(x))!=i
        predicted.append(float(np.exp(model(x[mask],scores[mask]).predict(x[i:i+1])[0])))
    return dict(actual=scores.tolist(),predicted=predicted,
        log_rmse=float(np.sqrt(np.mean((np.log(predicted)-np.log(scores))**2))),
        scope='Leave-one-parameter-set-out diagnostic, not held-out battery validation')
