"""Conditional electrical fit with measured shell temperature and fixed RC C.

Positive R(T)=Rref exp[-alpha(T-Tref)]; the shell is an observed proxy, not
a calculated core temperature. No temperature curve is fitted or shifted.
"""
import copy

import numpy as np
from scipy.optimize import least_squares

from .characterization import SOC, hats
from .soc_polarization import state
from .soc_polarization import R_SOC, resistance_basis
from .polarization import variable_resistance


def solve(rows, seed, soc_dependence=False, nonlinear=False):
    n=len(SOC);base=np.asarray(seed['ocv_v'])
    tref=float(np.median(rows[0]['trace']['temperature_c']))
    resistance=seed.get('r1_reference_ohm',seed.get('r1_ohm'))
    cap=seed['polarization_capacitance_f'] if 'polarization_capacitance_f' in seed else seed['tau_s']/resistance
    count=len(R_SOC) if soc_dependence else 1
    alpha0=seed.get('r0_alpha_per_k',.03);alpha1=seed.get('r1_alpha_per_k',.03)
    # R0 entries remain linear; R1/C positive log parameters, two thermal slopes.
    offset=2*n+1+int(nonlinear)
    retained_r=seed.get('r1_ohm_by_soc',[resistance]*count) if soc_dependence else [resistance]
    scale_seed=seed.get('instantaneous_current_scale_a',5*seed['c20_discharge_capacity_ah'])
    prior=np.r_[np.zeros(n),seed['r0_ohm'],alpha0,
                [np.log(scale_seed)] if nonlinear else [],np.log(retained_r),alpha1,np.log(cap)]
    penalty=np.zeros((2*(n-1)+count-1,len(prior)))
    for j,w in enumerate((.3,1.)):
        penalty[j*(n-1):(j+1)*(n-1),j*n:(j+1)*n]=w*np.diff(np.eye(n),axis=0)
    if count>1:penalty[2*(n-1):,offset:offset+count]=.01*np.diff(np.eye(count),axis=0)
    for r in rows:
        a=r['trace'];b=hats(1+a['ah']/seed['c20_discharge_capacity_ah'])
        dt=a['temperature_c']-tref
        rb=resistance_basis(1+a['ah']/seed['c20_discharge_capacity_ah']) if soc_dependence else np.ones((len(dt),1))
        r.update(basis=b,delta_t=dt,rbasis=np.c_[rb,-dt],target=a['voltage']-b@base)
    def fit(full,start):
        cache={}
        def calculate(p):
            if 'p' in cache and np.array_equal(cache['p'],p):return cache['value']
            residual=[penalty@(p-prior),.001*(p-prior)]
            jacobian=[penalty,.001*np.eye(len(p))]
            for r in rows:
                a=r['trace'];mask=r['selected'] if full else r['selected']&~r['check']
                b=r['basis'][mask];d=r['delta_t'][mask];i=a['current'][mask]
                v,j=state(a['time'],a['current'],r['rbasis'],p[offset:],r['initial_current_a'],r['initial_elapsed_s'])
                scale=np.exp(-p[2*n]*d)
                if nonlinear:
                    current_scale=np.exp(p[2*n+1]);x=i/current_scale
                    drive=current_scale*np.arcsinh(x)
                    derivative=(b@p[n:2*n])*scale*current_scale*(np.arcsinh(x)-x/np.sqrt(1+x*x))
                else:drive=i
                ohmic=(b@p[n:2*n])*drive*scale
                w=np.sqrt(r['weight']/mask.sum())
                residual.append(w*(b@p[:n]+ohmic+v[mask]-r['target'][mask]))
                parts=[b,b*(drive*scale)[:,None],(-d*ohmic)[:,None]]
                if nonlinear:parts.append(derivative[:,None])
                parts.append(j[mask]);jacobian.append(w*np.column_stack(parts))
            value=np.concatenate(residual),np.vstack(jacobian);cache.update(p=p.copy(),value=value)
            return value
        result=least_squares(lambda p:calculate(p)[0],start,jac=lambda p:calculate(p)[1],
            bounds=(np.r_[np.full(n,-.1),np.full(n,1e-6),0.,[np.log(.001)] if nonlinear else [],np.full(count,np.log(1e-6)),0.,np.log(10.)],
                    np.r_[np.full(n,.1),np.ones(n),.2,[np.log(1e5)] if nonlinear else [],np.zeros(count),.2,np.log(1e7)]),
            x_scale='jac',max_nfev=180,ftol=1e-8,xtol=1e-8,gtol=1e-8)
        if not result.success:raise ValueError('Temperature impedance fit: '+result.message)
        return result.x,result.nfev
    p,steps=fit(False,prior);score=0.
    for r in rows:
        a=r['trace'];mask=r['selected']&r['check'];b=r['basis']
        v,_=state(a['time'],a['current'],r['rbasis'],p[offset:],r['initial_current_a'],r['initial_elapsed_s'])
        drive=np.exp(p[2*n+1])*np.arcsinh(a['current']/np.exp(p[2*n+1])) if nonlinear else a['current']
        e=b@p[:n]+(b@p[n:2*n])*drive*np.exp(-p[2*n]*r['delta_t'])+v-r['target']
        score+=r['weight']*float(np.mean(e[mask]**2))
    p,full_steps=fit(True,p)
    if np.any(np.diff(base+p[:n])<0):raise ValueError('Nonmonotonic candidate OCV')
    model=copy.deepcopy(seed)
    for key in ('tau_s','r1_ohm','rc_branches'):model.pop(key,None)
    model.update(electrical_model='measured_shell_temperature_fixed_capacitance',
        ocv_v=(base+p[:n]).tolist(),r0_ohm=p[n:2*n].tolist(),temperature_reference_c=tref,
        r0_alpha_per_k=float(p[2*n]),r1_reference_ohm=float(np.exp(p[offset+count-1])),
        r1_alpha_per_k=float(p[-2]),polarization_capacitance_f=float(np.exp(p[-1])),
        current_interpolation='right_hold',temperature_input='Measured shell; core and autonomous thermal feedback unqualified',
        selection=dict(fit_block_rmse_v=float(np.sqrt(score)),training_nfev=steps,full_nfev=full_steps))
    if soc_dependence:
        model.update(r1_soc=R_SOC.tolist(),r1_ohm_by_soc=np.exp(p[offset:offset+count]).tolist())
    if nonlinear:
        model.update(instantaneous_current_scale_a=float(np.exp(p[2*n+1])),
            instantaneous_law='R_eff(SOC,T)*Iscale*asinh(I/Iscale); passive effective fast drop, not identified metallic resistance',
            instantaneous_heat='I*Vdrop, nonnegative; no instantaneous stored energy')
    return model


def evaluate(model,trace,initial_i=0.,elapsed=0.):
    t=trace['time'];i=trace['current'];d=trace['temperature_c']-model['temperature_reference_c']
    soc=1+trace['ah']/model['c20_discharge_capacity_ah']
    reference=(np.exp(np.interp(soc,model['r1_soc'],np.log(model['r1_ohm_by_soc'])))
               if 'r1_ohm_by_soc' in model else model['r1_reference_ohm'])
    r=reference*np.exp(-model['r1_alpha_per_k']*d)
    c=model['polarization_capacitance_f'];v0=initial_i*r[0]*-np.expm1(-elapsed/(r[0]*c))
    account=variable_resistance(t,i,r[1:],c,v0,'right_hold')
    b=hats(soc)
    scale=model.get('instantaneous_current_scale_a')
    drive=scale*np.arcsinh(i/scale) if scale is not None else i
    drop=drive*(b@model['r0_ohm'])*np.exp(-model['r0_alpha_per_k']*d)
    prediction=b@model['ocv_v']+drop+account['voltage_v']
    error=prediction-trace['voltage']
    return dict(voltage_rmse_v=float(np.sqrt(np.mean(error**2))),voltage_max_abs_v=float(abs(error).max()),
        soc_min=float(soc.min()),soc_max=float(soc.max()),
        rc_max_interval_residual_j=float(abs(account['residual_j']).max()),
        rc_resistor_heat_j=float(account['resistor_heat_j'].sum()),
        rc_storage_change_j=float(account['capacitor_energy_j'][-1]-account['capacitor_energy_j'][0]),
        rc_work_j=float(account['branch_work_j'].sum()),temperature_input='measured shell',
        instantaneous_heat_right_endpoint_j=float(np.sum(np.diff(t)*i[1:]*drop[1:])),
        current_interpolation='right_hold'),prediction
