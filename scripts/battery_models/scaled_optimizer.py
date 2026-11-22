"""Bounded scalar-loss descent with fixed Jacobian column preconditioning.

An alternative to residual Gauss-Newton for strongly coupled aging laws.
Only parameter search coordinates change; every score uses the true model.
"""
import numpy as np
from scipy.optimize import minimize


def minimize_residual(residual,jacobian,start,lower,upper,max_steps=100,
                      domain_exceptions=(),on_reject=None):
    start=np.asarray(start,dtype=float);lower=np.asarray(lower);upper=np.asarray(upper)
    initial=np.asarray(residual(start));derivative=np.asarray(jacobian(start))
    norms=np.linalg.norm(derivative,axis=0)
    units=np.divide(1.,norms,out=np.ones_like(norms),where=norms>1e-12)
    initial_value=.5*float(initial@initial);initial_gradient=(derivative.T@initial)*units
    def evaluate(coordinates):
        if np.array_equal(coordinates,np.zeros_like(coordinates)):
            return initial_value,initial_gradient
        point=start+coordinates*units
        try:
            errors=np.asarray(residual(point))
        except domain_exceptions as error:
            if on_reject is not None:on_reject(point,error)
            # Unsupported physical proposals are rejected, not integrated with
            # clipped states. The admissible initial value is strictly better.
            return max(1e12,initial_value*1e6),np.zeros_like(coordinates)
        # A failed derivative probe is not an admissible trial rejection.
        matrix=np.asarray(jacobian(point))
        return .5*float(errors@errors),(matrix.T@errors)*units
    result=minimize(evaluate,np.zeros_like(start),method='L-BFGS-B',jac=True,
        bounds=list(zip((lower-start)/units,(upper-start)/units)),
        options=dict(maxiter=max_steps,maxls=12,ftol=1e-11,gtol=1e-8,maxcor=20))
    result.scaled_gradient=result.jac.copy();result.x=start+result.x*units
    result.cost=float(result.fun);result.parameter_units=units
    result.active_mask=np.where(result.x-lower<=1e-8*np.maximum(1.,abs(lower)),-1,
                        np.where(upper-result.x<=1e-8*np.maximum(1.,abs(upper)),1,0))
    projected=result.scaled_gradient.copy()
    projected[(result.active_mask==-1)&(projected>0)]=0
    projected[(result.active_mask==1)&(projected<0)]=0
    result.optimality=float(np.linalg.norm(projected,ord=np.inf))
    return result


def minimize_whitened_residual(residual,jacobian,start,lower,upper,max_steps=100,
                               domain_exceptions=(),on_reject=None):
    """Fixed SVD coordinates with exact linear physical parameter bounds.

    Column normalization alone leaves nearly collinear kinetic coefficients.
    Rotate those columns and limit amplification of the weakest directions.
    The floor changes the search metric only, never the scored residual.
    Separate function/gradient calls avoid derivatives at rejected line steps.
    """
    from scipy.optimize import LinearConstraint
    start=np.asarray(start,dtype=float);lower=np.asarray(lower);upper=np.asarray(upper)
    initial=np.asarray(residual(start));matrix=np.asarray(jacobian(start))
    norms=np.linalg.norm(matrix,axis=0)
    units=np.divide(1.,norms,out=np.ones_like(norms),where=norms>1e-12)
    _,singular,rotation=np.linalg.svd(matrix*units,full_matrices=False)
    if len(singular)!=len(start) or singular[0]<=0:raise ValueError('Full search coordinate space required')
    basis=(units[:,None]*rotation.T)/np.maximum(singular,1e-3*singular[0])
    scales=np.linalg.norm(basis,axis=1)
    constraint=LinearConstraint(basis/scales[:,None],(lower-start)/scales,(upper-start)/scales)
    def physical_point(y):
        point=start+basis@y
        slack=1e-10*np.maximum(1.,np.maximum(abs(lower),abs(upper)))
        if np.any(point<lower-slack) or np.any(point>upper+slack):
            raise ValueError("Search violates its linear parameter constraints")
        # Linear-constraint roundoff only; never clamp a simulated state.
        return np.minimum(upper,np.maximum(lower,point))
    initial_cost=.5*float(initial@initial)
    cached_point=np.zeros_like(start);cached_errors=initial;cached_matrix=matrix
    def value(y):
        nonlocal cached_point,cached_errors,cached_matrix
        if not np.array_equal(y,cached_point):
            point=physical_point(y)
            try:errors=np.asarray(residual(point))
            except domain_exceptions as error:
                if on_reject is not None:on_reject(point,error)
                return max(1e12,initial_cost*1e6)
            if errors.shape!=initial.shape or not np.isfinite(errors).all():raise ValueError('Invalid residual')
            cached_point=y.copy();cached_errors=errors;cached_matrix=None
        return .5*float(cached_errors@cached_errors)
    def gradient(y):
        nonlocal cached_matrix
        value(y)
        if not np.array_equal(y,cached_point):raise ValueError('Gradient at rejected physical point')
        if cached_matrix is None:cached_matrix=np.asarray(jacobian(physical_point(y)))
        return basis.T@(cached_matrix.T@cached_errors)
    result=minimize(value,np.zeros_like(start),jac=gradient,method='SLSQP',constraints=[constraint],
                    options=dict(maxiter=max_steps,ftol=1e-9))
    result.scaled_gradient=np.asarray(result.jac).copy();result.x=physical_point(result.x)
    result.cost=float(result.fun);result.parameter_units=units
    result.active_mask=np.where(result.x-lower<=1e-8*np.maximum(1.,abs(lower)),-1,
                        np.where(upper-result.x<=1e-8*np.maximum(1.,abs(upper)),1,0))
    result.optimality=float(np.linalg.norm(result.scaled_gradient,ord=np.inf))
    # This gradient is unprojected: constrained stationarity also needs KKT
    # multipliers, which older scipy SLSQP does not expose.
    result.optimality_scope='Unprojected gradient in SVD search coordinates'
    if np.any(result.x<lower-1e-8) or np.any(result.x>upper+1e-8):
        raise ValueError('Optimizer returned a physically out-of-bounds point')
    return result


def minimize_bounded_residual(residual,jacobian,start,lower,upper,max_steps=100,
                              domain_exceptions=(),on_reject=None,refresh_interval=1,parameter_metric="columns",stop_when=None,on_step=None):
    """Damped bounded Gauss-Newton with actual-loss backtracking.

    Each linear least-squares step stays in the original parameter box.
    Damping penalizes the proposed step only, not the experimental residual.
    No small-change-in-loss convergence test substitutes for stationarity.
    Optional normalized Broyden updates reuse accepted physical residuals
    between full Jacobians; poor prediction or stationarity forces refresh.
    Explicit bounds scaling avoids letting one stiff, correlated response
    shrink every shared parameter step. It changes damping geometry only;
    actual residuals, parameter bounds and acceptance remain identical.
    """
    from scipy.optimize import lsq_linear,OptimizeResult
    if not isinstance(refresh_interval,int) or refresh_interval<1:
        raise ValueError("Positive integer Jacobian refresh interval required")
    if parameter_metric not in ('columns','bounds'):raise ValueError('Unknown search parameter metric')
    point=np.asarray(start,dtype=float).copy();lower=np.asarray(lower);upper=np.asarray(upper)
    if parameter_metric=='bounds' and (not np.isfinite(upper-lower).all() or np.any(upper<=lower)):
        raise ValueError('Finite positive parameter spans required')
    def search_units(matrix):
        if parameter_metric=='bounds':return upper-lower
        norms=np.linalg.norm(matrix,axis=0)
        return np.divide(1.,norms,out=np.ones_like(norms),where=norms>1e-12)
    if np.any(point<lower) or np.any(point>upper):raise ValueError('Initial point outside parameter bounds')
    errors=np.asarray(residual(point));evaluations=1;derivatives=0;damping=1e-3;history=[]
    if errors.ndim!=1 or not np.isfinite(errors).all():raise ValueError('Finite vector residual required')
    shape=errors.shape;cost=.5*float(errors@errors);success=False;message='Iteration limit reached'
    matrix=None;matrix_age=0;optimality=float('inf');mask=np.zeros(len(point),dtype=int)
    for iteration in range(max_steps):
        if stop_when is not None and stop_when(point,errors):
            success=True;message='Requested accepted-point target reached; not a stationarity claim';break
        fresh=refresh_interval==1 or matrix is None or matrix_age>=refresh_interval
        if fresh:
            matrix=np.asarray(jacobian(point));derivatives+=1;matrix_age=0
        units=search_units(matrix)
        scaled=matrix*units;gradient=scaled.T@errors
        mask=np.where(point-lower<=1e-10*np.maximum(1.,abs(lower)),-1,
                      np.where(upper-point<=1e-10*np.maximum(1.,abs(upper)),1,0))
        projected=gradient.copy();projected[(mask==-1)&(projected>0)]=0.;projected[(mask==1)&(projected<0)]=0.
        optimality=float(np.linalg.norm(projected,ord=np.inf))
        if optimality<1e-10:
            if not fresh:
                matrix=None
                continue
            success=True;message='Projected scaled gradient converged';break
        accepted=False
        for attempt in range(4):
            augmented=np.vstack([scaled,np.sqrt(damping)*np.eye(len(point))])
            target=np.r_[-errors,np.zeros(len(point))]
            step=lsq_linear(augmented,target,bounds=((lower-point)/units,(upper-point)/units),tol=1e-10,max_iter=100).x
            direction=scaled@step;slope=float(errors@direction)
            if not np.isfinite(slope) or slope>=0:damping*=10.;continue
            for backtrack in range(14):
                fraction=2.**(-backtrack)
                # Convex interpolation of a bounded step is feasible. Only
                # floating-point parameter-bound roundoff is corrected here.
                proposal=np.minimum(upper,np.maximum(lower,point+fraction*units*step))
                evaluations+=1
                try:trial=np.asarray(residual(proposal))
                except domain_exceptions as error:
                    if on_reject is not None:on_reject(proposal,error)
                    continue
                if trial.shape!=shape or not np.isfinite(trial).all():raise ValueError('Invalid physical residual')
                trial_cost=.5*float(trial@trial)
                if trial_cost<=cost+1e-4*fraction*slope:
                    predicted=-fraction*slope-.5*fraction**2*float(direction@direction)
                    ratio=(cost-trial_cost)/predicted if predicted>0 else 0.
                    history.append(dict(iteration=iteration+1,cost=trial_cost,step_fraction=fraction,damping=damping,ratio=ratio,projected_gradient_before=optimality,jacobian_age=matrix_age))
                    if refresh_interval>1:
                        displacement=(proposal-point)/units
                        length=float(displacement@displacement)
                        # Broyden update in the normalized parameter metric.
                        # Only accepted actual physical residuals supply secants.
                        if length>1e-24 and .2<=ratio<=2.:
                            scaled+=np.outer(trial-errors-scaled@displacement,displacement)/length
                            matrix=scaled/units;matrix_age+=1
                        else:
                            matrix=None
                    point=proposal;errors=trial;cost=trial_cost;accepted=True
                    if on_step is not None:on_step(point.copy(),dict(history[-1]))
                    if fraction<.25 or ratio<.25:damping*=4.
                    elif ratio>.75:damping=max(1e-12,damping/3.)
                    break
            if accepted:break
            damping*=10.
        if not accepted:
            if not fresh:
                matrix=None
                continue
            message='No resolvable bounded descent step';break
    # Report a derivative at the returned point, rather than the preceding
    # accepted iterate; this is also the last local numerical check.
    matrix=np.asarray(jacobian(point));derivatives+=1
    units=search_units(matrix)
    gradient=(matrix.T@errors)*units
    mask=np.where(point-lower<=1e-10*np.maximum(1.,abs(lower)),-1,
                  np.where(upper-point<=1e-10*np.maximum(1.,abs(upper)),1,0))
    gradient[(mask==-1)&(gradient>0)]=0.;gradient[(mask==1)&(gradient<0)]=0.
    return OptimizeResult(x=point,cost=cost,fun=errors,success=success,message=message,
        nfev=evaluations,njev=derivatives,optimality=float(np.linalg.norm(gradient,ord=np.inf)),
        optimality_scope='Projected gradient in '+parameter_metric+' search coordinates',
        active_mask=mask,step_history=history)
