"""Joint constrained GP acquisition with separately censored observations."""
import math
import numpy as np
from scipy.special import ndtr
from scipy.stats import qmc
from bounded_bayes import GaussianProcess, expected_improvement, trust_region
from .refinement import propose_refinement
from .model import in_region


def propose_joint(observations, dimension, initial, *, seed=20261114, pool_size=4096, bounds=None):
    lower,upper=bounds if bounds is not None else (np.zeros(dimension),np.ones(dimension))
    # Preserve off-region evidence in the history, but do not let it pull the
    # anchor back into the failed fast-depletion regime.
    observations=[r for r in observations if in_region(r["x"],(lower,upper))]
    if not observations:
        if not in_region(initial,(lower,upper)):
            raise ValueError("Initial point outside focused region")
        return np.asarray(initial),dict(method="declared-initial-point")
    used=np.asarray([r["x"] for r in observations])
    step=len(observations)
    pool=qmc.Sobol(dimension,scramble=True,seed=(seed+104729*step)%(2**32)).random_base2(
        int(math.ceil(math.log2(pool_size))))
    unit_pool=pool.copy()
    pool=lower+(upper-lower)*pool
    feasible=[r for r in observations if r.get("complete") and
              r.get("constraint")==0 and r.get("objective") is not None]
    if not feasible:
        return propose_refinement(observations, seed=seed, pool_size=pool_size, bounds=(lower,upper))
    radius=trust_region(observations)
    if feasible:
        center=np.asarray(min(feasible,key=lambda r:r["objective"])["x"])
        lo=np.maximum(lower,center-radius/2);hi=np.minimum(upper,center+radius/2)
        count=3*len(pool)//4
        pool[:count]=lo+(hi-lo)*unit_pool[:count]
    distance=np.min(np.linalg.norm(pool[:,None,:]-used[None,:,:],axis=2),axis=1)
    keep=distance>1e-4;pool=pool[keep];distance=distance[keep]
    probability=np.ones(len(pool))
    constraint_predictions={}
    for name in ("vent","primary","secondary","warmup","thermal"):
        known=[r for r in observations if name in r.get("constraint_observations",{})]
        if not known:continue
        # Unknown/censored future events are not entered as false successes.
        x=[r["x"] for r in known];y=[r["constraint_observations"][name] for r in known]
        mean,sd=GaussianProcess(x,y).predict(pool)
        # Numerical/MC noise floor in dimensionless constraint units.
        sd=np.sqrt(sd*sd+.05**2)
        chance=np.clip(ndtr(-mean/sd),1e-8,1.)
        probability*=chance
        constraint_predictions[name]=(mean,sd,len(known))
    mode="joint-gp-feasibility"
    if feasible:
        loss=np.log1p([r["objective"] for r in feasible])
        mean,sd=GaussianProcess([r["x"] for r in feasible],loss).predict(pool)
        ei=expected_improvement(mean,sd,float(np.min(loss)))
        acquisition=ei*probability
        mode="joint-gp-constrained-expected-improvement"
        if step%8==7:
            acquisition=sd*probability*(.1+distance)
            mode="joint-gp-uncertainty-exploration"
    else:
        # Before any complete feasible trajectory, learn a feasible joint region.
        # No cooling score is fitted from a truncated prefix.
        acquisition=probability*(.05+distance)
    index=int(np.argmax(acquisition))
    info=dict(method=mode,feasible_probability=float(probability[index]),
              minimum_distance=float(distance[index]),trust_radius=radius,
              observations=step,feasible_completed=len(feasible),
              constraints={name:dict(mean=float(v[0][index]),sd=float(v[1][index]),samples=v[2])
                           for name,v in constraint_predictions.items()},
              warning="Surrogate uncertainty is not a physical confidence interval")
    if feasible:info["expected_improvement"]=float(ei[index])
    return pool[index],info
