"""Shared shell-observation replay; geometry and bath remain per experiment."""
import numpy as np
from .cell_thermal import network, replay, multi_rc_heat, interval_operator

ENTROPY_SOC=np.linspace(0,1,5)


def prepare(rows,model):
    for r in rows:
        a=r['trace'];r['heat']=multi_rc_heat(a,model)
        r['soc']=1+a['ah']/model['c20_discharge_capacity_ah']
        r.setdefault('ambient_k',float(a['temperature_c'][0]+273.15))
        r['selected']=np.r_[True,np.floor(a['time'][1:]/10)!=np.floor(a['time'][:-1]/10)]
        r['check']=(np.floor(a['time']/300).astype(int)%5)==4
    return rows


def simulate(p,row,layers=None):
    layers=layers or row.get('radial_layers',24)
    geometry=row['geometry'];a=row['trace'];dt=np.diff(a['time']);ambient=row['ambient_k']
    key=tuple(p[:3])+(layers,)
    if row.get('_network_key')!=key:
        net=network(geometry,*np.exp(p[:3]),layers=layers)
        row['_network_key']=key;row['_network']=net
        row['_operator']=interval_operator(net,a['time'])
    net=row['_network'];core=np.full(len(dt),ambient)
    entropy=np.interp((row['soc'][:-1]+row['soc'][1:])/2,ENTROPY_SOC,p[3:])*1e-3
    for _ in range(12):
        current=(a['current'][:-1]+a['current'][1:])/2 if a.get('current_interpolation')=='linear' else a['current'][1:]
        reversible=dt*current*core*entropy
        out=replay(net,a['time'],row['heat']['heat_j']+reversible,ambient,a['temperature_c'][0]+273.15,operator=row['_operator'])
        updated=(out['core_k'][:-1]+out['core_k'][1:])/2
        change=float(max(abs(updated-core)));core=updated
        if change<1e-7:break
    if change>=1e-7:raise ValueError('Reversible heat feedback did not converge')
    out['reversible_heat_j']=reversible
    return out,net


def curve(row,out):
    a=row['trace'];ids=np.unique(np.linspace(0,len(a['time'])-1,min(1600,len(a['time']))).astype(int))
    return dict(id=row['id'],description=row.get('description','Shell target; contents calculated; explicit boundary assumption'),
        time_s=a['time'][ids].tolist(),current_a=a['current'][ids].tolist(),
        measured_c=a['temperature_c'][ids].tolist(),predicted_c=(out['shell_k'][ids]-273.15).tolist(),
        core_c=(out['core_k'][ids]-273.15).tolist(),bath_c=[row['ambient_k']-273.15]*len(ids))
