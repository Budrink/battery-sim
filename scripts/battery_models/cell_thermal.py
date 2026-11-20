"""Small conservative finite-volume thermal models for intact individual cells.

Cylindrical annuli and pouch half-thickness slabs are distinct geometries.
The outer casing has its own physical heat capacity; measured temperatures
observe that casing, never the volume-average contents. Geometry/material
priors and fixture h must be recorded by the caller. Not a native promotion.
"""
import numpy as np
from scipy.linalg import eigh, solve_banded
from scripts.hg2.thermal_network import _phi


def network(geometry, volumetric_capacity, conductivity, h, layers=3):
    if min(volumetric_capacity,conductivity,h)<=0 or layers<2:
        raise ValueError('Positive thermal parameters and multiple contents layers required')
    wall=geometry['wall_m'];rho=geometry['shell_density_kg_m3'];cp=geometry['shell_cp_j_kg_k']
    steel_k=geometry['shell_conductivity_w_m_k']
    if geometry['kind']=='cylinder':
        r=geometry['radius_m'];length=geometry['length_m'];inside=r-wall;height=length-2*wall
        if min(inside,height)<=0:raise ValueError('Casing exceeds cylinder')
        edges=np.linspace(0,inside,layers+1)
        center=np.sqrt((edges[:-1]**2+edges[1:]**2)/2)
        volumes=np.pi*np.diff(edges**2)*height
        total=np.pi*r*r*length;area=2*np.pi*r*(length+r)
        adjacent=2*np.pi*conductivity*height/np.log(center[1:]/center[:-1])
        contact=geometry.get('contents_contact_h_w_m2_k',np.inf)
        axial_ratio=geometry.get('axial_conductivity_ratio',1.)
        if min(contact,axial_ratio)<=0:raise ValueError('Positive contact and axial conductivity required')
        outer=1/(np.log(inside/center[-1])/(2*np.pi*conductivity*height)+
                 np.log(r/inside)/(2*np.pi*steel_k*height)+1/(contact*2*np.pi*inside*height))
        # Each annulus also conducts axially through the two end caps. Isotropic
        # contents is an explicit prior, not a fitted axial/radial anisotropy.
        ends=2*(volumes/height)/(height/(2*conductivity*axial_ratio)+wall/steel_k+1/contact)
    elif geometry['kind']=='pouch':
        width=geometry['width_m'];length=geometry['length_m'];thick=geometry['thickness_m']
        inside=thick/2-wall
        if inside<=0:raise ValueError('Casing exceeds pouch')
        face=width*length;dx=inside/layers
        volumes=np.full(layers,2*face*dx)
        total=face*thick;area=2*face  # slab: broad-face cooling; edge area excluded
        adjacent=np.full(layers-1,2*face*conductivity/dx)
        outer=2*face/(dx/(2*conductivity)+wall/steel_k);ends=np.zeros(layers)
    else:raise ValueError('Explicit cylinder or pouch geometry required')
    capacity=np.r_[volumes*volumetric_capacity,(total-volumes.sum())*rho*cp]
    if np.any(capacity<=0):raise ValueError('Nonpositive physical capacity')
    lap=np.zeros((layers+1,layers+1))
    def connect(a,b,g):
        lap[a,a]+=g;lap[b,b]+=g;lap[a,b]-=g;lap[b,a]-=g
    for j,g in enumerate(adjacent):connect(j,j+1,g)
    connect(layers-1,layers,outer)
    for j,g in enumerate(ends):connect(j,layers,g)
    boundary=np.zeros(layers+1);boundary[-1]=area*h;lap[-1,-1]+=boundary[-1]
    return spectral_network(capacity,lap,boundary,volumes/volumes.sum(),area)


def spectral_network(capacity,lap,boundary,weights,area=None):
    root=np.sqrt(capacity);rates,vectors=eigh(lap/root[:,None]/root[None,:])
    distribution=np.r_[weights,0.]
    return dict(capacity=capacity,root=root,rates=rates,vectors=vectors,boundary=boundary,
                source=vectors.T@(distribution/root),bath=vectors.T@(boundary/root),
                volume_weights=weights,surface_area_m2=area)


def effective_pouch(core_capacity,shell_capacity,through_thickness_g,boundary_g,layers=24):
    """Plane slab in C/G units when single-cell dimensions are not published.

    G=2*A*k/L_half, C=2*A*L_half*Cv. No arbitrary dimensions are assigned and
    k/Cv/h cannot be recovered separately without geometry. Film capacity is
    finite; its negligible thickness resistance is an explicit prior.
    """
    if min(core_capacity,shell_capacity,through_thickness_g,boundary_g)<=0 or layers<2:
        raise ValueError('Positive slab capacities and conductances required')
    capacity=np.r_[np.full(layers,core_capacity/layers),shell_capacity]
    lap=np.zeros((layers+1,layers+1))
    for j in range(layers):
        g=through_thickness_g*layers*(2 if j==layers-1 else 1)
        lap[j,j]+=g;lap[j+1,j+1]+=g;lap[j,j+1]-=g;lap[j+1,j]-=g
    boundary=np.zeros(layers+1);boundary[-1]=boundary_g;lap[-1,-1]+=boundary_g
    return spectral_network(capacity,lap,boundary,np.full(layers,1/layers))


def interval_operator(net,time):
    dt=np.diff(time);x=-dt[:,None]*net['rates']
    return dict(decay=np.exp(x),first=dt[:,None]*_phi(x,1),
                second=dt[:,None]**2*_phi(x,2))


def replay(net,time,energy,bath_k,initial_k,*,full_state=False,operator=None):
    t=np.asarray(time);dt=np.diff(t);energy=np.asarray(energy)
    bath=np.broadcast_to(bath_k,t.shape)
    if energy.shape!=dt.shape or np.any(dt<0) or np.any((dt==0)&(energy!=0)):
        raise ValueError('Forward times and interval energy required')
    if not all(np.isfinite(a).all() for a in (t,energy,bath)):
        raise ValueError('Finite inputs required')
    power=np.divide(energy,dt,out=np.zeros_like(energy),where=dt>0)
    op=interval_operator(net,t) if operator is None else operator
    decay=op['decay']
    forcing=power[:,None]*net['source']+((bath[:-1]+bath[1:])/2)[:,None]*net['bath']
    drive=op['first']*forcing
    initial=net['vectors'].T@(np.broadcast_to(initial_k,net['capacity'].shape)*net['root'])
    modal=np.empty((len(t),len(initial)))
    for j in range(len(initial)):
        matrix=np.zeros((2,len(t)));matrix[0]=1.;matrix[1,:-1]=-decay[:,j]
        modal[:,j]=solve_banded((1,0),matrix,np.r_[initial[j],drive[:,j]],check_finite=False)
    shell_weight=net['vectors'][-1]/net['root'][-1]
    core_weight=net['vectors'].T@np.r_[net['volume_weights']/net['root'][:-1],0.]
    integral=op['first']*modal[:-1]+op['second']*forcing
    boundary=integral@net['bath']-dt*(bath[:-1]+bath[1:])/2*net['boundary'].sum()
    storage=np.diff(modal,axis=0)@(net['vectors'].T@net['root'])
    result=dict(shell_k=modal@shell_weight,core_k=modal@core_weight,
                boundary_out_j=boundary,stored_change_j=storage,
                source_heat_j=energy,residual_j=energy-boundary-storage)
    if full_state:result['state_k']=(modal@net['vectors'].T)/net['root']
    return result


def multi_rc_heat(trace,model):
    """Exact passive RC losses plus I²R(SOC) for right-held logged current."""
    from .multi_rc import branch_current
    from .polarization import ledger
    t=np.asarray(trace['time'],dtype=float);dt=np.diff(t);i=np.asarray(trace['current'],dtype=float)
    soc=1+trace['ah']/model['c20_discharge_capacity_ah']
    # Integral of piecewise-linear R along each linear SOC interval, including
    # table boundaries. No heat gain fitted independently of terminal voltage.
    knots=np.asarray(model['soc']);res=np.asarray(model['r0_ohm'])
    values=np.r_[0.,np.cumsum(np.diff(knots)*(res[:-1]+res[1:])/2)]
    def primitive(s):
        ids=np.clip(np.searchsorted(knots,s,side='right')-1,0,len(knots)-2)
        d=s-knots[ids];m=np.diff(res)[ids]/np.diff(knots)[ids]
        result=values[ids]+res[ids]*d+.5*m*d*d
        return np.where(s<knots[0],(s-knots[0])*res[0],
                        np.where(s>knots[-1],values[-1]+(s-knots[-1])*res[-1],result))
    ds=np.diff(soc);mean=np.interp(soc[:-1],knots,res)
    np.divide(np.diff(primitive(soc)),ds,out=mean,where=abs(ds)>1e-12)
    convention=trace.get('current_interpolation','right_hold')
    if convention=='right_hold':ohmic=dt*i[1:]**2*mean
    elif convention=='linear':
        points,weights=np.polynomial.legendre.leggauss(8);ohmic=np.zeros_like(dt)
        for f,w in zip((points+1)/2,weights/2):
            sample_i=i[:-1]+f*np.diff(i)
            sample_soc=soc[:-1]+dt*(f*i[:-1]+.5*f*f*np.diff(i))/(3600*model['c20_discharge_capacity_ah'])
            ohmic+=w*dt*sample_i**2*np.interp(sample_soc,knots,res)
    else:raise ValueError('Unknown current interpolation')
    polar=np.zeros_like(dt);residual=0.
    for branch in model['rc_branches']:
        r=branch['resistance_ohm'];tau=branch['tau_s']
        account=ledger(t,i,r*branch_current(trace,tau),r,tau,convention)
        polar+=account['resistor_heat_j'];residual=max(residual,float(max(abs(account['residual_j']))))
    return dict(heat_j=ohmic+polar,ohmic_heat_j=ohmic,polarization_heat_j=polar,rc_residual_j=residual)
