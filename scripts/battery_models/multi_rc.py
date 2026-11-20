"""Training-only comparison of one versus two passive polarization branches.

Each branch has constant positive R and C. No branch energy is counted as
heat until dissipated. This offline candidate does not install native physics.
"""
import argparse
import copy
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear, minimize, LinearConstraint
from scipy.linalg import solve_banded

from .characterization import SOC, hats, filtered_current
from .polarization import ledger
from .sources import save, digest

TAU_CHOICES = [(x,) for x in (1., 3., 10., 30., 100., 300.)]+[
    (.3, 10.), (1., 30.), (3., 100.), (10., 300.)]


def branch_current(trace, tau, initial_i=0., elapsed=0.):
    t=trace['time'];i=trace['current']
    dt=np.diff(t)
    if tau <= 0 or np.any(dt < 0):raise ValueError('Positive tau and forward clock required')
    # Exact same right-held recurrence, solved in O(N) compiled banded code.
    matrix=np.zeros((2,len(t)));matrix[0]=1.;matrix[1,:-1]=-np.exp(-dt/tau)
    gain=-np.expm1(-dt/tau)
    convention=trace.get('current_interpolation','right_hold')
    if convention=='right_hold':forcing=gain*i[1:]
    elif convention=='linear':
        x=dt/tau;right=np.divide(np.expm1(-x),x,out=np.full_like(x,-1.),where=x>0)+1
        small=x<1e-4;z=x[small];right[small]=z/2-z*z/6+z**3/24-z**4/120
        forcing=(gain-right)*i[:-1]+right*i[1:]
    else:raise ValueError('Unknown current interpolation')
    rhs=np.r_[initial_i*-np.expm1(-elapsed/tau),forcing]
    return solve_banded((1,0),matrix,rhs,check_finite=True)


def monotonic_fit(matrix, target, lower, upper, base, initial):
    """Bounded quadratic fit with increasing OCV, not output curve clipping."""
    n=len(base);difference=np.zeros((n-1,matrix.shape[1]))
    difference[:,:n]=np.diff(np.eye(n),axis=0)
    gram=matrix.T@matrix;linear=matrix.T@target
    result=minimize(lambda p:.5*p@gram@p-linear@p,initial,
                    jac=lambda p:gram@p-linear,method='SLSQP',
                    bounds=list(zip(lower,upper)),
                    constraints=[LinearConstraint(difference,-np.diff(base),np.inf)],
                    options=dict(ftol=1e-12,maxiter=500))
    if not result.success or np.min(np.diff(base+result.x[:n])) < -1e-8:
        raise ValueError('Monotonic constrained RC fit failed: '+result.message)
    return result.x


def solve(rows, seed, tau_choices=TAU_CHOICES, constrain_monotonic=False):
    n=len(SOC);base=np.asarray(seed['ocv_v']);best=None;history=[]
    for r in rows:
        a=r['trace'];b=hats(1+a['ah']/seed['c20_discharge_capacity_ah'])
        r['base_matrix']=np.c_[b,b*a['current'][:,None]]
        r['target']=a['voltage']-b@base
        r['states']={tau:branch_current(a,tau,r['initial_current_a'],r['initial_elapsed_s'])
                     for tau in sorted({t for ts in tau_choices for t in ts})}
    for taus in tau_choices:
        count=len(taus);size=2*n+count
        penalty=np.zeros((2*(n-1),size))
        for j,w in enumerate((.3,1.)):
            penalty[j*(n-1):(j+1)*(n-1),j*n:(j+1)*n]=w*np.diff(np.eye(n),axis=0)
        resistance = (sum(b['resistance_ohm'] for b in seed['rc_branches'])
                      if 'rc_branches' in seed else seed['r1_ohm'])
        prior=np.r_[np.zeros(n),seed['r0_ohm'],np.full(count,resistance/count)]
        for r in rows:r['matrix']=np.column_stack([r['base_matrix']]+[r['states'][tau] for tau in taus])
        def fit(full):
            matrices=[penalty,.001*np.eye(size)];targets=[np.zeros(len(penalty)),.001*prior]
            for r in rows:
                if not r['weight']:continue
                ids=r['selected'] if full else r['selected']&~r['check']
                w=np.sqrt(r['weight']/ids.sum())
                matrices.append(w*r['matrix'][ids]);targets.append(w*r['target'][ids])
            matrix=np.vstack(matrices);target=np.concatenate(targets)
            lower=np.r_[np.full(n,-.1),np.full(n+count,1e-6)]
            upper=np.r_[np.full(n,.1),np.full(n+count,1.)]
            result=lsq_linear(matrix,target,
                bounds=(lower,upper),
                tol=1e-10,max_iter=200)
            if not result.success:raise ValueError('RC fit did not converge')
            if constrain_monotonic:
                return monotonic_fit(matrix,target,lower,upper,base,prior)
            return result.x
        p=fit(False);score=0.
        for r in rows:
            if not r['weight']:continue
            mask=r['selected']&r['check']
            score+=r['weight']*np.mean((r['matrix'][mask]@p-r['target'][mask])**2)
        full=fit(True);monotonic=bool(np.all(np.diff(base+full[:n])>=(-1e-8 if constrain_monotonic else 0)))
        history.append(dict(taus_s=list(taus),fit_block_rmse_v=float(np.sqrt(score)),monotonic_ocv=monotonic))
        if monotonic and (best is None or score<best[0]):best=(score,taus,full.copy())
    if best is None:raise ValueError('No monotonic candidate')
    _,taus,p=best;model=copy.deepcopy(seed)
    # Remove single-branch fields so old evaluators cannot silently ignore RC2.
    for key in ('tau_s','r1_ohm','polarization_capacitance_f'):model.pop(key,None)
    model.update(ocv_v=(base+p[:n]).tolist(),r0_ohm=p[n:2*n].tolist(),
                 rc_branches=[dict(tau_s=tau,resistance_ohm=float(r),capacitance_f=float(tau/r)) for tau,r in zip(taus,p[2*n:])],
                 current_interpolation=next(iter({r['trace'].get('current_interpolation','right_hold') for r in rows})) if len({r['trace'].get('current_interpolation','right_hold') for r in rows})==1 else 'per_source',selection=history,electrical_model='passive_multi_rc')
    return model


def evaluate(model, trace, initial_i=0., elapsed=0.):
    t=trace['time'];i=trace['current'];soc=1+trace['ah']/model['c20_discharge_capacity_ah']
    b=hats(soc);v=b@model['ocv_v']+i*(b@model['r0_ohm'])
    residual=0.;heat=0.;storage=0.;work=0.
    for branch in model['rc_branches']:
        r=branch['resistance_ohm'];tau=branch['tau_s']
        if not np.isclose(branch['capacitance_f'],tau/r,rtol=1e-12,atol=0):raise ValueError('Inconsistent RC')
        vp=r*branch_current(trace,tau,initial_i,elapsed);v+=vp
        account=ledger(t,i,vp,r,tau,trace.get('current_interpolation','right_hold'))
        residual=max(residual,float(np.max(abs(account['residual_j']))))
        heat+=float(account['resistor_heat_j'].sum())
        storage+=float(account['capacitor_energy_j'][-1]-account['capacitor_energy_j'][0])
        work+=float(account['branch_work_j'].sum())
    e=v-trace['voltage']
    return dict(voltage_rmse_v=float(np.sqrt(np.mean(e**2))),voltage_max_abs_v=float(abs(e).max()),
                soc_min=float(soc.min()),soc_max=float(soc.max()),
                rc_max_interval_residual_j=residual,rc_resistor_heat_j=heat,
                rc_storage_change_j=storage,rc_work_j=work,
                source_sha256=trace.get('source_sha256'),current_interpolation=trace.get('current_interpolation','right_hold')),v


if __name__=='__main__':
    from .samsung_joint import run
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('prior','output','audit'):parser.add_argument(key,type=Path)
    args=parser.parse_args()
    # Keep each warm group's established training family from selected v2.
    # No final or development voltage outcome selects this candidate grid.
    args.output.mkdir(parents=True,exist_ok=False)
    save(args.output/'plan.json',dict(prior=str(args.prior),prior_sha256=digest(args.prior),
        choices=[list(x) for x in TAU_CHOICES],selection='300s training blocks only; same priors and family weights as v2',
        weights={'25degC':0.,'40degC':.5},native_installed=False,final_read=False))
    for group,weight in (('25degC',0.),('40degC',.5)):
        run(args.prior,args.output/group,args.audit,weight,solver=solve,evaluator=evaluate,
            extra_sources=('multi_rc.py','polarization.py'),groups=(group,))
