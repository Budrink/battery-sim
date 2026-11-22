"""Charge-conserving circuit driven by measured current and temperature.

This is a conditional electrical observation, not an autonomous thermal model.
The3-second fast branch and two charge volumes retain the inherited circuit.
"""
import ctypes
from pathlib import Path
import subprocess

import numpy as np

from .charge_diffusion import potential, EPS


def fresh_component(total, fresh):
    """Allow only log/exp roundoff at the zero-age-excess boundary."""
    value=total if fresh is None else fresh
    if not np.isfinite([total,value]).all() or total<=0 or value<0:
        raise ValueError('Positive total and nonnegative fresh transport required')
    if value>total:
        if value-total>8*np.finfo(float).eps*total:
            raise ValueError('Nonnegative transport age excess required')
        value=total
    return value


class Circuit:
    def __init__(self, folder):
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
        source=Path(__file__).with_suffix('.cpp')
        copied=folder/source.name;copied.write_bytes(source.read_bytes())
        library=folder/'thermal_charge_diffusion.so'
        result=subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(copied),'-o',str(library)],capture_output=True,text=True)
        (folder/'build.log').write_text(result.stdout+result.stderr);result.check_returncode()
        self.library=ctypes.CDLL(str(library.resolve()))
        self.run=self.library.thermal_charge_trajectory
        pointer=np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags='C_CONTIGUOUS')
        self.run.argtypes=[ctypes.c_size_t,pointer,pointer,pointer,pointer,pointer]
        self.run.restype=ctypes.c_int
        self.modes=self.library.thermal_charge_modes
        self.modes.argtypes=[ctypes.c_size_t,pointer,pointer,pointer,pointer,pointer,pointer,pointer,pointer]
        self.modes.restype=ctypes.c_int

    def trajectory(self,time,current,temperature,*,capacity,fraction,tau_25,
                   theta_tau,fast_r,initial_soc,fresh_tau_25=None):
        time,current,temperature=(np.ascontiguousarray(x,dtype=float) for x in (time,current,temperature))
        if time.ndim!=1 or current.shape!=time.shape or temperature.shape!=time.shape:
            raise ValueError('Current and temperature must share the original time grid')
        share=fresh_component(tau_25,fresh_tau_25)/tau_25
        parameters=np.array([capacity,fraction,tau_25,theta_tau,fast_r,initial_soc,share],dtype=float)
        if not np.isfinite(parameters).all():raise ValueError('Finite electrical parameters required')
        state=np.empty((len(time),4))
        result=self.run(len(time),time,current,temperature,parameters,state.ravel())
        if result:raise ValueError(f'Measured-temperature electrical integration failed: {result}')
        return dict(mean=state[:,0],surface=state[:,1],bulk=state[:,2],fast=state[:,3])

    def three_volume(self,time,current,temperature,*,capacity,fraction,tau_25,
                     theta_tau,fast_r,initial_soc,slow_ratio,deep_fraction,fresh_tau_25=None,initial_nodes=None):
        time,current,temperature=(np.ascontiguousarray(x,dtype=float) for x in (time,current,temperature))
        if time.ndim!=1 or current.shape!=time.shape or temperature.shape!=time.shape:
            raise ValueError('Current and temperature must share the original time grid')
        if not (capacity>0 and 0<fraction<1 and tau_25>0 and slow_ratio>=1 and 0<deep_fraction<1 and fast_r>=0):
            raise ValueError('Passive finite charge reservoirs required')
        fractions=np.array([fraction,(1-fraction)*(1-deep_fraction),(1-fraction)*deep_fraction])
        matrix=np.zeros((3,3))
        for node,tau in ((1,tau_25),(2,tau_25*slow_ratio)):
            conductance=fractions[0]*fractions[node]/(fractions[0]+fractions[node])/tau
            matrix[0,0]+=conductance;matrix[node,node]+=conductance
            matrix[0,node]-=conductance;matrix[node,0]-=conductance
        root=np.sqrt(fractions)
        rates,vectors=np.linalg.eigh(matrix/root[:,None]/root[None,:])
        if abs(rates[0])>1e-10*max(rates[-1],1e-12) or min(rates[1:])<=0:
            raise ValueError('Invalid conservative diffusion spectrum')
        share=fresh_component(tau_25,fresh_tau_25)/tau_25
        modes=np.zeros(2)
        if initial_nodes is not None:
            nodes=np.asarray(initial_nodes,dtype=float)
            if nodes.shape!=(3,) or not np.isfinite(nodes).all() or np.any(nodes<0) or np.any(nodes>1):
                raise ValueError('Initial charge reservoirs outside physical domain')
            initial_soc=float(fractions@nodes)
            modes=vectors[:,1:].T@(root*nodes)
        parameters=np.array([capacity,theta_tau,fast_r,initial_soc,share,*modes],dtype=float)
        state=np.empty((len(time),5))
        result=self.modes(len(time),time,current,temperature,parameters,fractions,
            np.ascontiguousarray(vectors[:,1:]).ravel(),np.ascontiguousarray(rates[1:]),state.ravel())
        if result:raise ValueError(f'Measured-temperature three-volume integration failed: {result}')
        return dict(mean=state[:,0],surface=state[:,1],bulk=state[:,2],deep=state[:,3],fast=state[:,4],fractions=fractions)


def voltage(state,current,temperature,ocv,r_25,theta_r,*,optimizer_extension=False,fresh_r_25=None):
    surface=state['surface']
    if optimizer_extension:
        clipped=np.clip(surface,0.,1.)
        slope=ocv[1]+ocv[2]/(clipped+EPS)+ocv[3]/(1-clipped+EPS)
        u=potential(clipped,ocv)+(surface-clipped)*slope
    else:
        if np.any(surface<0) or np.any(surface>1):raise ValueError('Charge outside physical domain')
        u=potential(surface,ocv)
    fresh=fresh_component(r_25,fresh_r_25)
    resistance=fresh*np.exp(theta_r*(298.15/(np.asarray(temperature)+273.15)-1))+r_25-fresh
    return u+np.asarray(current)*resistance+state['fast']


def conditional_cutoff(circuit,time,current,temperature,duration,parameters,ocv,r_25,theta_r,threshold=2.5,*,fresh_r_25=None):
    """Own cutoff under observed CC temperature, then an explicit held boundary.

After the experimental stop, continue the last CC temperature/current instead
of incorrectly applying the experiment's rest cooling to a still discharging
model. The computational bracket past cutoff is never a physical trajectory.
"""
    mask=np.asarray(time)<=duration
    t=np.asarray(time)[mask];i=np.asarray(current)[mask];temp=np.asarray(temperature)[mask]
    load=float(np.median(i))
    if load>=0 or len(t)<2:raise ValueError('Observed CC discharge required')
    horizon=max(t[-1]+1.,1.05*parameters['capacity']*3600/abs(load))
    future=np.arange(t[-1]+1.,horizon+1.,1.)
    boundary=(float(t[-1]),float(temp[-1]),load)
    t=np.r_[t,future];i=np.r_[i,np.full(len(future),load)];temp=np.r_[temp,np.full(len(future),temp[-1])]
    method=circuit.three_volume if 'slow_ratio' in parameters else circuit.trajectory

    def evaluate(times,currents,temperatures):
        state=method(times,currents,temperatures,**parameters)
        v=voltage(state,currents,temperatures,ocv,r_25,theta_r,optimizer_extension=True,fresh_r_25=fresh_r_25)
        found=np.flatnonzero(v<=threshold)
        if not len(found):raise ValueError('Cutoff not bracketed before stock depletion')
        return state,v,int(found[0])

    state,v,k=evaluate(t,i,temp)
    refinement_knots=[]
    for refinement in range(8):
        if k==0 or t[k]-t[k-1]<=.001:break
        # Refining a temperature-varying step changes its endpoint voltage.
        # Keep the remaining CC continuation: the crossing can move beyond
        # the old right endpoint, so that endpoint is not a fixed bracket.
        inserted=np.linspace(t[k-1],t[k],65)[1:]
        refinement_knots.extend(inserted.tolist())
        refined=np.r_[t[:k],inserted,t[k+1:]]
        new_i=np.interp(refined,t,i);new_temp=np.interp(refined,t,temp)
        state,v,k=evaluate(refined,new_i,new_temp);t,i,temp=refined,new_i,new_temp
    else:raise ValueError('Cutoff refinement did not converge')
    if k==0:fraction=0.;stop=float(t[0]);amount=0.
    else:
        fraction=float((threshold-v[k-1])/(v[k]-v[k-1]))
        stop=float(t[k-1]+fraction*(t[k]-t[k-1]))
        # Integrate the linearly interpolated terminal current to the event.
        before=-np.sum(np.diff(t[:k])*(i[:k-1]+i[1:k]))/7200
        interval=stop-t[k-1];last_i=i[k-1]+fraction*(i[k]-i[k-1])
        amount=float(before-interval*(i[k-1]+last_i)/7200)
    event_state={key:float(values[0] if k==0 else values[k-1]+fraction*(values[k]-values[k-1]))
                 for key,values in state.items() if key!='fractions'}
    valid=all(-1e-10<=event_state[key]<=1+1e-10 for key in ('surface','bulk','deep') if key in event_state)
    return dict(seconds=stop,capacity_ah=amount,event='voltage_cutoff',valid_domain=valid,
                state=event_state,temperature_boundary_after_source=dict(start_s=boundary[0],temperature_c=boundary[1],current_a=boundary[2]),
                refinement_knots_s=[value for value in refinement_knots if value<=stop],
                extrapolated_cc_seconds=max(0.,stop-boundary[0]))
