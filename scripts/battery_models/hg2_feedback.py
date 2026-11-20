"""Reference warm impedance feedback with fixed capacitor energy storage.

SOC input is explicit: measured/publisher SOC does not become closed SOC just
because thermal feedback is enabled. No native or abuse qualification implied.
"""
import numpy as np
from .polarization import variable_resistance


def warm_parameters(profile, soc, temperature_k):
    cold=profile['temperature_groups']['25degC'];hot=profile['temperature_groups']['40degC']
    cap=float(cold['polarization_capacitance_f'])
    if not np.isclose(cap, hot['polarization_capacitance_f'], rtol=1e-12, atol=0):
        raise ValueError('Thermal RC feedback requires a common fixed capacitance')
    fraction=(np.asarray(temperature_k)-298.15)/15
    r0cold=np.interp(soc,cold['soc'],cold['r0_ohm'])
    r0hot=np.interp(soc,hot['soc'],hot['r0_ohm'])
    # Positive interpolation, continued outside warm support and reported by
    # the caller. No temperature clamp or artificial heat sink.
    r0=np.exp((1-fraction)*np.log(r0cold)+fraction*np.log(r0hot))
    r1=np.exp((1-fraction)*np.log(cold['r1_ohm'])+fraction*np.log(hot['r1_ohm']))
    u25=np.interp(soc,cold['soc'],cold['ocv_v'])
    u40=np.interp(soc,hot['soc'],hot['ocv_v'])
    return r0,r1,cap,u25+fraction*(u40-u25)


def dissipative_feedback(profile,time_s,current_a,soc,core_k,*,initial_rc_v=0.,r0_factor=None):
    t,i,soc,core=map(lambda x:np.asarray(x,dtype=float),(time_s,current_a,soc,core_k))
    if not all(a.shape==t.shape for a in (i,soc,core)) or t.ndim!=1 or len(t)<2:
        raise ValueError('Synchronized thermal/electrical histories required')
    if not all(np.isfinite(a).all() for a in (t,i,soc,core)) or np.any(np.diff(t)<=0):
        raise ValueError('Finite forward histories required')
    dt=np.diff(t)
    factor=np.ones_like(t) if r0_factor is None else np.asarray(r0_factor,dtype=float)
    if factor.shape!=t.shape or not np.isfinite(factor).all() or np.any(factor<=0):
        raise ValueError('Positive finite R0 aging factor required at every knot')
    _,r1,cap,_=warm_parameters(profile,(soc[:-1]+soc[1:])/2,(core[:-1]+core[1:])/2)
    rc=variable_resistance(t,i,r1,cap,initial_v=initial_rc_v)
    nodes,weights=np.polynomial.legendre.leggauss(3)
    knots=np.asarray(profile['temperature_groups']['25degC']['soc'])
    # Batch all SOC-knot segments; retain exactly the same three-point
    # quadrature as the scalar reference without a Python loop per interval.
    ds=np.diff(soc);index=np.arange(len(dt))
    indices=[index,index];positions=[np.zeros_like(dt),np.ones_like(dt)]
    for knot in knots:
        x=np.divide(knot-soc[:-1],ds,out=np.zeros_like(ds),where=ds!=0)
        mask=(x>0)&(x<1)
        indices.append(index[mask]);positions.append(x[mask])
    k=np.concatenate(indices);x=np.concatenate(positions)
    order=np.lexsort((x,k));k=k[order];x=x[order]
    same=k[1:]==k[:-1];left=x[:-1][same];right=x[1:][same];k=k[:-1][same]
    quadrature=(left[:,None]+right[:,None])/2+(right-left)[:,None]*nodes/2
    sample_soc=soc[k,None]+ds[k,None]*quadrature
    sample_core=core[k,None]+np.diff(core)[k,None]*quadrature
    r0,_,_,_=warm_parameters(profile,sample_soc,sample_core)
    current=i[k,None]+np.diff(i)[k,None]*quadrature
    scale=factor[k,None]+np.diff(factor)[k,None]*quadrature
    energy=dt[k]*(right-left)/2*((r0*scale*current**2)@weights)
    ohmic=np.bincount(k,weights=energy,minlength=len(dt))
    r0,_,_,ocv=warm_parameters(profile,soc,core)
    return dict(ohmic_heat_j=ohmic,polarization_heat_j=rc['resistor_heat_j'],
                heat_j=ohmic+rc['resistor_heat_j'],rc=rc,
                voltage_v=ocv+i*r0*factor+rc['voltage_v'])
