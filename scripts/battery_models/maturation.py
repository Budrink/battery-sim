"""Offline partially reversible damage; no SOC, heat or chemistry refund.

P is persistent damage, L labile damage, D=P+L. Generation enters L only.
For n=0 at rest L relaxes with tau: fraction f becomes P, 1-f recovers.
For n>0 recovery is additionally inhibited by (1-P)^n. Reversibility
depends on the state history, not global calendar age alone.
New damage remains labile in an old cell. An explicit optional hypothesis
normalizes charge loading by the predicted surviving fraction 1-P.
"""
import ctypes
import math
from pathlib import Path
import subprocess
import weakref

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import expit
from scipy.sparse import csr_matrix

from .reversible_aging_pair import weighted_exposure

BOUNDS=([-16.,-16.,math.log(.0001),0.,-9.21,math.log(.02)],
        [3.,8.,math.log(.2),15.,9.21,math.log(300.)])


def coefficients(p):
    a,b,d0=np.exp(p[:3]);fraction=float(expit(p[4]));tau=float(np.exp(p[5]))
    return dict(a=float(a),b=float(b),d0=float(d0),beta=float(p[3]),
                fixed_fraction=fraction,tau_days=tau,
                recovery_rate_per_day=(1-fraction)/tau,fixation_rate_per_day=fraction/tau)


def interval(persistent,labile,dt,positive_rate,a,b,d0,fraction,tau,tolerance=1e-10,recovery_power=0.,load_per_surviving=False,generation_power=2.):
    """Independent DOP853 reference, including exact unloaded relaxation."""
    values=(persistent,labile,dt,positive_rate,a,b,d0,fraction,tau,recovery_power,generation_power)
    if not all(math.isfinite(v) and v>=0 for v in values) or d0==0 or tau==0:
        raise ValueError('Invalid state, rate or time')
    if persistent+labile>1 or fraction>1 or generation_power<1:raise ValueError('Invalid stock/fraction/power')
    if positive_rate==0 and recovery_power==0:
        moved=labile*(-math.expm1(-dt/tau))
        return persistent+fraction*moved,labile*math.exp(-dt/tau)
    if positive_rate==0 and labile==0:
        return persistent,0.
    # DOP853's embedded error norm squares its components: an unloaded
    # residual near 1e-170 can cause 0/0 before the stock itself underflows.
    # Integrate the same equations in a normalized coordinate, without
    # deleting residual damage or changing the compiled production solver.
    scale=labile if positive_rate==0 and 0<labile<1e-100 else 1.
    def rhs(_,y):
        persistent_now=y[0];labile_now=y[1]*scale
        if persistent_now==1 and labile_now==0:return 0.,0.
        d=persistent_now+labile_now
        stress=positive_rate/(1-y[0]) if load_per_surviving else positive_rate
        g=(a/(d+d0)+b*d**generation_power)*stress*(1-d)
        return fraction*labile_now/tau,g/scale-(fraction+(1-fraction)*(1-y[0])**recovery_power)*y[1]/tau
    sol=solve_ivp(rhs,(0,dt),(persistent,labile/scale),method='DOP853',rtol=tolerance,atol=tolerance*.001)
    if not sol.success:raise ValueError(sol.message)
    p,l=sol.y[:,-1];l*=scale
    if p<persistent-1e-12 or l < -1e-12 or p+l>1+1e-12:raise ValueError('Stock ledger failed')
    return float(p),float(l)


def result(case,persistent,labile):
    damage=persistent+labile;available=1-damage;positions=case['positions']
    if available[positions[0]]<=0:raise ValueError('No initial accessible stock')
    return dict(prediction=available[positions]/available[positions[0]],
                persistent=persistent,labile=labile,damage=damage,available=available)


def reference(p,case,subdivisions=1,recovery_power=0.,load_per_surviving=False,generation_power=2.):
    c=coefficients(p);q=weighted_exposure(case,c['beta']);dt=np.diff(case['edges'])
    fixed=np.zeros(len(dt)+1);labile=np.zeros_like(fixed)
    for i,t in enumerate(dt):
        fixed[i+1],labile[i+1]=interval(fixed[i],labile[i],t,q[i]/t,
            c['a'],c['b'],c['d0'],c['fixed_fraction'],c['tau_days'],1e-10/subdivisions,recovery_power,load_per_surviving,generation_power)
    return result(case,fixed,labile)


class Simulator:
    def __init__(self,folder,recovery_power=0.,load_per_surviving=False,generation_power=2.):
        self.load_per_surviving=bool(load_per_surviving)
        self.recovery_power=float(recovery_power)
        self.generation_power=float(generation_power)
        if not math.isfinite(self.generation_power) or self.generation_power<1:raise ValueError('Invalid generation power')
        if not math.isfinite(self.recovery_power) or self.recovery_power<0:raise ValueError("Invalid recovery power")
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
        source=Path(__file__).with_name('maturation_kernel.cpp');copied=folder/source.name
        copied.write_bytes(source.read_bytes());library=folder/'maturation.so'
        build=subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(copied),'-o',str(library)],capture_output=True,text=True)
        (folder/'build.log').write_text(build.stdout+build.stderr);build.check_returncode()
        self.library=ctypes.CDLL(str(library.resolve()));self.run=self.library.maturation_history
        pointer=np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags='C_CONTIGUOUS')
        self.run.argtypes=[ctypes.c_size_t,pointer,pointer,pointer,ctypes.c_double,pointer,pointer]
        self.run.restype=ctypes.c_int
        self._forcing=[]

    def exposure(self,case,beta):
        # Input histories are immutable during a fit. Preserve the exact
        # voltage quadrature; avoid repeatedly reading mostly-zero matrices.
        self._forcing=[item for item in self._forcing if item[0]() is not None]
        for original,sparse in self._forcing:
            if original() is case['dose']:break
        else:
            sparse={'voltage':case['voltage']}
            for key in ('dose','positive_m1','positive_m2'):
                if key in case:sparse[key]=csr_matrix(case[key])
            self._forcing.append((weakref.ref(case['dose']),sparse))
        return weighted_exposure(sparse,beta)

    def __call__(self,p,case,reversible=True,subdivisions=1):
        if not reversible:raise ValueError('Maturation law has distinct parameter semantics')
        c=coefficients(p)
        q=np.ascontiguousarray(self.exposure(case,c['beta']))
        dt=np.ascontiguousarray(np.diff(case['edges']))
        if q.ndim!=1 or dt.ndim!=1 or q.shape!=dt.shape:
            raise ValueError('Exactly one exposure value per time interval required')
        co=np.array([c['a'],c['b'],c['d0'],c['fixed_fraction'],1/c['tau_days'],self.recovery_power,float(self.load_per_surviving),self.generation_power])
        if self.generation_power<1:raise ValueError('Invalid generation power')
        if not np.all(np.isfinite(co)) or not np.all(co>=0) or c['d0']<=0 or subdivisions<=0:raise ValueError('Invalid coefficients')
        if not np.all(np.isfinite(dt)) or not np.all(dt>0):raise ValueError('Forward finite time required')
        if not np.all(np.isfinite(q)) or not np.all(q>=0):raise ValueError('Invalid exposure')
        fixed=np.empty(len(dt)+1);labile=np.empty_like(fixed)
        code=self.run(len(dt),dt,q,co,1e-10/subdivisions,fixed,labile)
        if code:raise ValueError(f'Maturation integration failed: {code}')
        return result(case,fixed,labile)
