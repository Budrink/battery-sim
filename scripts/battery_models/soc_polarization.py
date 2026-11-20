"""Offline candidate: SOC-dependent positive R with one fixed physical C.

The exact right-held recurrence is solved as a bidiagonal system. Its analytic
sensitivities permit fitting without decimating the electrical input history.
This is not a native solver installation or a thermal qualification.
"""
import argparse
import copy
from pathlib import Path

import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import least_squares

from .characterization import SOC, hats
from .polarization import variable_resistance
from .sources import save, digest

R_SOC=np.array([0., .1, .2, 1.])


def resistance_basis(soc):
    return np.stack([np.interp(soc,R_SOC,row) for row in np.eye(len(R_SOC))],axis=1)


def state(time,current,basis,log_parameters,initial_i=0.,elapsed=0.):
    r=np.exp(basis@log_parameters[:-1]);c=np.exp(log_parameters[-1])
    x=np.diff(time)/(r[1:]*c);decay=np.exp(-x);gain=-np.expm1(-x)
    matrix=np.zeros((2,len(time)));matrix[0]=1.;matrix[1,:-1]=-decay
    initial_x=elapsed/(r[0]*c);initial_decay=np.exp(-initial_x)
    forcing=np.r_[initial_i*r[0]*-np.expm1(-initial_x),gain*r[1:]*current[1:]]
    v=solve_banded((1,0),matrix,forcing,check_finite=False)
    jac_rhs=np.zeros((len(time),len(log_parameters)))
    jac_rhs[0,:-1]=initial_i*r[0]*(-np.expm1(-initial_x)-initial_decay*initial_x)*basis[0]
    jac_rhs[0,-1]=-initial_i*r[0]*initial_decay*initial_x
    common=decay*x*(v[:-1]-r[1:]*current[1:])
    jac_rhs[1:,:-1]=(common+gain*r[1:]*current[1:])[:,None]*basis[1:]
    jac_rhs[1:,-1]=common
    return v,solve_banded((1,0),matrix,jac_rhs,check_finite=False)


def solve(rows,seed):
    n=len(SOC);base=np.asarray(seed['ocv_v'])
    prior=np.r_[np.zeros(n),seed['r0_ohm'],np.full(4,np.log(seed['r1_ohm'])),np.log(seed['polarization_capacitance_f'])]
    penalty=np.zeros((2*(n-1)+3,len(prior)))
    for j,w in enumerate((.3,1.)):
        penalty[j*(n-1):(j+1)*(n-1),j*n:(j+1)*n]=w*np.diff(np.eye(n),axis=0)
    penalty[-3:,2*n:2*n+4]=.001*np.diff(np.eye(4),axis=0)
    for row in rows:
        a=row['trace'];soc=1+a['ah']/seed['c20_discharge_capacity_ah'];b=hats(soc)
        row['linear']=np.c_[b,b*a['current'][:,None]]
        row['target']=a['voltage']-b@base;row['rbasis']=resistance_basis(soc)
    def fit(full,start):
        cache={}
        def calculate(p):
            if 'p' in cache and np.array_equal(cache['p'],p):return cache['result']
            residual=[penalty@(p-prior),.001*(p-prior)]
            jacobian=[penalty,.001*np.eye(len(p))]
            for row in rows:
                if not row['weight']:continue
                a=row['trace'];v,j=state(a['time'],a['current'],row['rbasis'],p[2*n:],row['initial_current_a'],row['initial_elapsed_s'])
                mask=row['selected'] if full else row['selected']&~row['check'];w=np.sqrt(row['weight']/mask.sum())
                residual.append(w*(row['linear'][mask]@p[:2*n]+v[mask]-row['target'][mask]))
                jacobian.append(w*np.c_[row['linear'][mask],j[mask]])
            result=np.concatenate(residual),np.vstack(jacobian)
            cache.update(p=p.copy(),result=result);return result
        result=least_squares(lambda p:calculate(p)[0],start,jac=lambda p:calculate(p)[1],
            bounds=(np.r_[np.full(n,-.1),np.full(n,1e-6),np.full(4,np.log(1e-5)),np.log(10.)],
                    np.r_[np.full(n,.1),np.ones(n),np.zeros(4),np.log(1e7)]),
            x_scale='jac',ftol=1e-8,xtol=1e-8,gtol=1e-8,max_nfev=150)
        if not result.success:raise ValueError('SOC polarization fit did not converge: '+result.message)
        return result.x,result.nfev
    training,steps=fit(False,prior);score=0.
    for row in rows:
        if not row['weight']:continue
        a=row['trace'];v,_=state(a['time'],a['current'],row['rbasis'],training[2*n:],row['initial_current_a'],row['initial_elapsed_s'])
        mask=row['selected']&row['check'];e=row['linear']@training[:2*n]+v-row['target']
        score+=row['weight']*np.mean(e[mask]**2)
    p,full_steps=fit(True,training)
    if np.any(np.diff(base+p[:n])<0):raise ValueError('Nonmonotonic candidate OCV')
    model=copy.deepcopy(seed)
    for key in ('tau_s','r1_ohm'):model.pop(key,None)
    model.update(electrical_model='soc_resistance_fixed_capacitance',current_interpolation='right_hold',
                 ocv_v=(base+p[:n]).tolist(),r0_ohm=p[n:2*n].tolist(),r1_soc=R_SOC.tolist(),
                 r1_ohm_by_soc=np.exp(p[2*n:2*n+4]).tolist(),polarization_capacitance_f=float(np.exp(p[-1])),
                 selection=dict(fit_block_rmse_v=float(np.sqrt(score)),training_nfev=steps,full_nfev=full_steps),
                 resistance_interval='right endpoint source-Ah SOC; logarithmic R interpolation',
                 initial_cc_state='constant initial R over unobserved CC interval; disclosed approximation')
    return model


def evaluate(model,trace,initial_i=0.,elapsed=0.):
    t=trace['time'];i=trace['current'];soc=1+trace['ah']/model['c20_discharge_capacity_ah']
    r=np.exp(np.interp(soc,model['r1_soc'],np.log(model['r1_ohm_by_soc'])))
    c=model['polarization_capacitance_f'];v0=initial_i*r[0]*-np.expm1(-elapsed/(r[0]*c))
    account=variable_resistance(t,i,r[1:],c,v0,'right_hold');b=hats(soc)
    prediction=b@model['ocv_v']+i*(b@model['r0_ohm'])+account['voltage_v'];e=prediction-trace['voltage']
    return dict(voltage_rmse_v=float(np.sqrt(np.mean(e**2))),voltage_max_abs_v=float(abs(e).max()),
                soc_min=float(soc.min()),soc_max=float(soc.max()),
                rc_max_interval_residual_j=float(abs(account['residual_j']).max()),
                rc_resistor_heat_j=float(account['resistor_heat_j'].sum()),
                rc_storage_change_j=float(account['capacitor_energy_j'][-1]-account['capacitor_energy_j'][0]),
                rc_work_j=float(account['branch_work_j'].sum()),source_sha256=trace.get('source_sha256'),
                current_interpolation='right_hold'),prediction


if __name__=='__main__':
    from .samsung_joint import run
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('prior','output','audit'):parser.add_argument(key,type=Path)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    save(args.output/'plan.json',dict(prior=str(args.prior),prior_sha256=digest(args.prior),
        r1_soc=R_SOC.tolist(),capacitance='fixed physical C fitted per temperature; no C(SOC)',
        selection='300s training blocks; weights match prior v2',weights={'25degC':0.,'40degC':.5},
        native_installed=False,final_read=False))
    for group,weight in (('25degC',0.),('40degC',.5)):
        run(args.prior,args.output/group,args.audit,weight,solver=solve,evaluator=evaluate,
            extra_sources=('soc_polarization.py','polarization.py'),groups=(group,))
