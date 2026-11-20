"""Accounted RC/ohmic heat into an intact native-derived thermal network.

An interval's electrical dissipation is deposited uniformly over that interval.
This preserves energy, but its time approximation needs step convergence before
qualification. This reference does not yet feed temperature back into impedance.
"""
import numpy as np
from .characterization import filtered_current
from .polarization import ledger
from scripts.hg2.thermal_network import _phi


def dissipative_heat(trace, model):
    """Publisher SOC conditioned heat; no I*Vp shortcut or duplicate RC loss."""
    t=trace['time'];i=trace['current'];dt=np.diff(t)
    if np.any(dt<0):raise ValueError('Time moves backwards')
    soc=1+trace['ah']/model['c20_discharge_capacity_ah']
    interpolation=trace.get('current_interpolation','linear')
    vp=model['r1_ohm']*filtered_current(t,i[:,None],model['tau_s'],interpolation)[:,0]
    rc=ledger(t,i,vp,model['r1_ohm'],model['tau_s'],interpolation)
    # Three-point Gauss integration of the declared piecewise-linear I and
    # source-SOC interpolants. Explicitly split at R(SOC) table knots first.
    ohmic=np.zeros(len(dt))
    knots=np.asarray(model['soc']);resistance=np.asarray(model['r0_ohm'])
    nodes,weights=np.polynomial.legendre.leggauss(3)
    for k,step in enumerate(dt):
        if step==0:continue
        ds=soc[k+1]-soc[k]
        inner=(knots-soc[k])/ds if ds!=0 else np.empty(0)
        edges=np.r_[0.,np.sort(inner[(inner>0)&(inner<1)]),1.]
        for left,right in zip(edges[:-1],edges[1:]):
            x=(left+right)/2+(right-left)*nodes/2
            r=np.interp(soc[k]+ds*x,knots,resistance)
            current=i[k+1] if interpolation=='right_hold' else i[k]+(i[k+1]-i[k])*x
            ohmic[k]+=step*(right-left)/2*np.dot(weights,r*current**2)
    if np.min(ohmic)<0:raise ValueError('Negative ohmic heat')
    return dict(ohmic_heat_j=ohmic,polarization_heat_j=rc['resistor_heat_j'],
                heat_j=ohmic+rc['resistor_heat_j'],rc=rc)


def replay_interval_energy(network,time,energy_j,bath_k,initial_k,*,return_final_state=False):
    """Exact thermal/boundary ledger for constant interval power, linear bath."""
    t,e,bath=map(lambda v:np.asarray(v,dtype=float),(time,energy_j,bath_k))
    dt=np.diff(t)
    if e.shape!=dt.shape or bath.shape!=t.shape or not len(dt) or np.any(dt<=0):
        raise ValueError('Positive interval lengths, one energy per interval and bath per knot required')
    if not all(np.isfinite(x).all() for x in (t,e,bath)):
        raise ValueError('Finite inputs required')
    state=network.vectors.T@(np.broadcast_to(initial_k,network.capacity.shape)*network.root_c)
    initial=state.copy();stored=[0.];boundary=[0.];observations={}
    weights={}
    for name in network.names:
        mask=network.objects==network.names.index(name)
        weights[name]=network.vectors.T@np.where(mask,network.root_c/network.capacity[mask].sum(),0.)
        observations[name]=[float(state@weights[name])]
    energy_weight=network.vectors.T@network.root_c
    # Clock intervals often repeat to roundoff; cache exact interval values.
    cache={}
    for k,step in enumerate(dt):
        if step not in cache:
            x=-network.rates*step
            cache[step]=(np.exp(x),_phi(x,1),_phi(x,2),_phi(x,3))
        decay,p1,p2,p3=cache[step]
        source=network.joule_source*(e[k]/step)+network.bath_source*bath[k]
        change=network.bath_source*(bath[k+1]-bath[k])
        integral=step*p1*state+step**2*(p2*source+p3*change)
        out=float(integral@network.bath_source-step*(bath[k]+bath[k+1])/2*network.boundary_conductance.sum())
        state=decay*state+step*(p1*source+p2*change)
        stored.append(float((state-initial)@energy_weight));boundary.append(boundary[-1]+out)
        for name,w in weights.items():observations[name].append(float(state@w))
    source=np.r_[0.,np.cumsum(e)];stored=np.asarray(stored);boundary=np.asarray(boundary)
    result=({k:np.asarray(v) for k,v in observations.items()},dict(source_heat_j=source,
        stored_change_j=stored,boundary_out_j=boundary,residual_j=stored-source+boundary))
    if return_final_state:
        return (*result,network.vectors@state/network.root_c)
    return result
