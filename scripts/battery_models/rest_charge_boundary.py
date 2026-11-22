"""Infer charge distribution from preceding relaxation, never future capacity."""
import numpy as np
from scipy.optimize import lsq_linear

from .charge_diffusion import initial_occupancy
from .thermal_charge_diffusion import fresh_component


def infer(circuit,row,parameters,electrical,resistance):
    if 'slow_ratio' not in parameters:raise ValueError('Three-volume boundary required')
    t=row['boundary_time'];temp=row['boundary_temperature'];current=row['boundary_current']
    if len(t)<3 or t[-1]<1200 or np.max(abs(current))>=.01:raise ValueError('Usable preceding rest required')
    f=parameters['fraction'];deep=parameters['deep_fraction'];fractions=np.array([f,(1-f)*(1-deep),(1-f)*deep]);root=np.sqrt(fractions)
    matrix=np.zeros((3,3))
    for j,tau in ((1,parameters['tau_25']),(2,parameters['tau_25']*parameters['slow_ratio'])):
        g=fractions[0]*fractions[j]/(fractions[0]+fractions[j])/tau
        matrix[0,0]+=g;matrix[j,j]+=g;matrix[0,j]-=g;matrix[j,0]-=g
    rates,vectors=np.linalg.eigh(matrix/root[:,None]/root[None,:])
    share=fresh_component(parameters['tau_25'],parameters.get('fresh_tau_25'))/parameters['tau_25']
    thermal=share*np.exp(parameters['theta_tau']*(298.15/(273.15+(temp[1:]+temp[:-1])/2)-1))+1-share
    elapsed=np.r_[0.,np.cumsum(np.diff(t)/thermal)]
    basis=np.tile(fractions,(len(t),1))
    for k in (1,2):basis+=np.exp(-rates[k]*elapsed)[:,None]*(vectors[0,k]*vectors[:,k]*root/root[0])[None,:]
    zero=dict(parameters,initial_soc=0.);zero.pop('initial_nodes',None)
    response=circuit.three_volume(t,current,temp,**zero)
    fresh=electrical['cells'][row['cell']]['r_25_ohm'] if electrical.get('additive_age_transport') else resistance
    ohmic=fresh*np.exp(electrical['theta_r']*(298.15/(temp+273.15)-1))+resistance-fresh
    # Discard the first minute to avoid an unknown initial 3-second RC state.
    selected=np.unique(np.searchsorted(t,np.linspace(60,t[-1],80)))
    ocv=electrical['common']['ocv_parameters']
    surface=np.array([initial_occupancy(v,ocv) for v in (row['boundary_voltage']-current*ohmic-response['fast'])[selected]])
    fit=lsq_linear(basis[selected],surface-response['surface'][selected],bounds=(0.,1.),tol=1e-11)
    if not fit.success:raise ValueError('Rest charge boundary identification failed')
    # Propagate the inferred finite stocks through the entire observed rest.
    end_time=np.r_[t,t[-1]+row['boundary_gap_s']]
    state=circuit.three_volume(end_time,np.r_[current,current[-1]],np.r_[temp,temp[-1]],**dict(parameters,initial_nodes=fit.x))
    nodes=np.array([state[k][-1] for k in ('surface','bulk','deep')])
    if np.any(nodes<0) or np.any(nodes>1):raise ValueError('Rest boundary left physical charge domain')
    return dict(nodes=nodes,initial_nodes=fit.x,rmse_soc=float(np.sqrt(np.mean((basis[selected]@fit.x+response['surface'][selected]-surface)**2))),
                condition_number=float(np.linalg.cond(basis[selected])),scope='Pre-discharge rest only; no capacity or loaded voltage used')
