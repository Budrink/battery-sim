"""Forward sensitivities of the existing finite-stock two-state aging law.

Optional search acceleration. Every proposed coefficient vector is still scored
by the original state/cutoff solvers. Unsupported constitutive variants are
rejected explicitly; this module neither supplies nor fits extra physics.
"""
import ctypes
from pathlib import Path
import subprocess
import numpy as np
from scipy.special import expit
from .joint_exposure_derivative import evaluate


class Sensitivity:
    def __init__(self, directory):
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
        source=Path(__file__).with_name('thermal_sensitivity_kernel.cpp')
        copied=directory/source.name;copied.write_bytes(source.read_bytes())
        library=directory/'thermal_sensitivity.so'
        build=subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(copied),'-o',str(library)],capture_output=True,text=True)
        (directory/'build.log').write_text(build.stdout+build.stderr);build.check_returncode()
        self.library=ctypes.CDLL(str(library.resolve()));self.call=self.library.sensitivity
        double=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        integer=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
        self.call.argtypes=[ctypes.c_size_t,ctypes.c_int,double,double,double,double,double,ctypes.c_double,ctypes.c_double,integer,ctypes.c_size_t,double]
        self.call.restype=ctypes.c_int

    def integrate(self, dt, exposure, derivative, coefficients, coefficient_derivative, positions, tolerance=2e-10, sensitivity_tolerance=2e-9):
        dt,exposure,derivative,coefficients,coefficient_derivative=(np.ascontiguousarray(x,dtype=float) for x in (dt,exposure,derivative,coefficients,coefficient_derivative))
        positions=np.ascontiguousarray(positions,dtype=np.int64)
        n=len(dt);m=coefficient_derivative.shape[1]
        if not 1<=m<=35 or coefficients.shape!=(9,) or coefficient_derivative.shape!=(9,m) or exposure.shape!=(n,4) or derivative.shape!=(n,4,m):raise ValueError('Invalid sensitivity dimensions')
        if any(not np.isfinite(x).all() for x in (dt,exposure,derivative,coefficients,coefficient_derivative)) or np.any(dt<=0) or np.any(exposure[:,:2]<0) or np.any(exposure[:,2:]<=0):raise ValueError('Invalid sensitivity forcing')
        if positions.ndim!=1 or len(positions)==0 or np.any(np.diff(positions)<0) or positions[0]<0 or positions[-1]>n:raise ValueError('Ordered physical endpoints required')
        result=np.empty((len(positions),2+2*m))
        code=self.call(n,m,dt,exposure,derivative,coefficients,coefficient_derivative,tolerance,sensitivity_tolerance,positions,len(positions),result)
        if code:raise ValueError(f'Sensitivity integration failed: {code}')
        return result

    def history(self,p,case,profile,active,positions):
        if profile.get('initial_reference_boundary') or profile.get('age_structured') or profile.get('age_transport_law')!='linear':raise ValueError('Unsupported sensitivity observation/boundary')
        f,df,co,dc=forcing(p,case,profile,active)
        return self.integrate(case['dt'],f,df,co,dc,positions)


def forcing(p,case,profile,active):
 if profile.get('forcing_arithmetic')!='float64-moments-v1':raise ValueError('Sensitivity requires explicit float64 moment arithmetic')
 if not(profile['thermal_recovery'] and profile['independent_recovery_activation'] and profile['warm_pulse'] and profile['shared_calendar_feedback']) or profile.get('recombination_complement') or p[25]!=0:raise ValueError('Unsupported variational law')
 n=len(case['dt']);m=len(active);slots={k:i for i,k in enumerate(active)}
 def feature(name,co,keys):
  val,jac=evaluate(case[name],co,n,gradient=True);result=np.zeros((n,m))
  for i,(k,scale) in enumerate(keys):
   if k in slots:result[:,slots[k]]+=scale*jac[:,i]
  return val,result
 warm,dw=feature('joint',[p[3],p[20],p[18],p[29]],[(3,1),(20,1),(18,1),(29,1)])
 cold,dcl=feature('joint',[p[3],p[20],-p[28],p[29]],[(3,1),(20,1),(28,-1),(29,1)])
 w=np.exp(p[27]);q=(warm+w*cold)/(1+w);dq=(dw+w*dcl)/(1+w)
 if 27 in slots:dq[:,slots[27]]+=w*(cold-warm)/(1+w)**2
 depth=bool(profile.get('pulse_charge_depth'));loaded=bool(profile.get('pulse_discharge_loaded'))
 co=[p[3],p[18]];keys=[(3,1),(18,1)]
 if depth:co.append(p[20]);keys.append((20,1))
 if loaded:co.append(p[29]);keys.append((29,1))
 pulse,dp=feature('pulse_joint',co,keys);q+=np.exp(p[32])*pulse;dq+=np.exp(p[32])*dp
 if 32 in slots:dq[:,slots[32]]+=np.exp(p[32])*pulse
 ratio=case['initial_transport_ratio'];q*=ratio**p[12];dq*=ratio**p[12]
 if 12 in slots:dq[:,slots[12]]+=q*np.log(ratio)
 cal,dcal=feature('calendar_joint',[p[16],p[17]],[(16,1),(17,1)]);cal*=np.exp(p[15]);dcal*=np.exp(p[15])
 if 15 in slots:dcal[:,slots[15]]+=cal
 fix,dfix=feature('calendar_joint',[0,p[19]],[(-1,0),(19,1)])
 rec,drec=feature('calendar_joint',[0,p[34]],[(-1,0),(34,1)])
 dt=case['dt'];f=np.stack([q,cal,fix,rec],axis=1)/dt[:,None]
 derivative=np.stack([dq,dcal,dfix,drec],axis=1)/dt[:,None,None]
 co=np.array([np.exp(p[0]),np.exp(p[1]),np.exp(p[2]),expit(p[4]),np.exp(-p[5]),p[22],p[23],np.exp(p[24]),p[31]])
 dc=np.zeros((9,m))
 for row,(k,value) in enumerate([(0,co[0]),(1,co[1]),(2,co[2]),(4,co[3]*(1-co[3])),(5,-co[4]),(22,1),(23,1),(24,co[7]),(31,1)]):
  if k in slots:dc[row,slots[k]]=value
 return f,derivative,co,dc

def observation_jacobian(p,case,electrical,active,outcome):
 """Jacobian of existing linear persistent/labile electrical observation."""
 m=len(active);P=outcome[:,0];L=outcome[:,1];dP=outcome[:,2:2+m];dL=outcome[:,2+m:]
 fresh=electrical['cells'][case['cell']];q0=p[6]*fresh['capacity_ah']/electrical['reference_capacity_ah']
 q=q0*(1-P-p[30]*L);tau=fresh['tau_25_s']+np.exp(p[7])*(p[9]*P+p[10]*L);res=fresh['r_25_ohm']+np.exp(p[8])*(p[11]*P+p[21]*L)
 dq=q0*(-dP-p[30]*dL);dt=np.exp(p[7])*(p[9]*dP+p[10]*dL);dr=np.exp(p[8])*(p[11]*dP+p[21]*dL)
 for j,k in enumerate(active):
  if k==6:dq[:,j]+=q/p[6]
  if k==30:dq[:,j]-=q0*L
  if k==7:dt[:,j]+=tau-fresh['tau_25_s']
  if k==9:dt[:,j]+=np.exp(p[7])*P
  if k==10:dt[:,j]+=np.exp(p[7])*L
  if k==8:dr[:,j]+=res-fresh['r_25_ohm']
  if k==11:dr[:,j]+=np.exp(p[8])*P
  if k==21:dr[:,j]+=np.exp(p[8])*L
 return np.stack([q,np.log(tau),np.log(res)],axis=1),np.stack([dq,dt/tau[:,None],dr/res[:,None]],axis=1)
