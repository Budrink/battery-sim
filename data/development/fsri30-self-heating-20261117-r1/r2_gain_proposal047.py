"""Conditional kinetic sensitivity: measured046 shell boundary, finite R1/R2.
Not a native trajectory, qualification, or prediction of changed shell feedback.
"""
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
rows=[];paths=[]
for line in (ROOT/'trial-046-heater-sharp-r2/trajectory.jsonl').open():
 r=json.loads(line)
 if 'batteries' not in r:continue
 if 'heat_paths' in r:
  links={k:v for k,v in r['heat_paths']['solid_links'].items() if k.startswith('B10 -> B10:case:')}
  paths.append((r['time_s'],sum(v['conductance_w_k'] for v in links.values())))
 r.pop('heat_paths',None);r.pop('valve_pixels',None);rows.append(r)
t=np.array([r['time_s'] for r in rows]);shell=np.array([np.mean([r['shells_c']['B10:case:'+f] for f in ['+x','-x','+y','-y']]) for r in rows]);cap=np.array([r['batteries']['B10']['contents_capacity_j_k'] for r in rows])
initial=min(rows,key=lambda r:abs(r['time_s']-1300));b=initial['batteries']['B10'];factors=np.r_[1.,np.arange(1.2,4.01,.05)];n=len(factors)
T=np.full(n,b['c']);H=np.full(n,b['protected_kg']);B=np.full(n,b['available_kg']);hit=np.full(n,np.nan);dt=.1
p=json.loads((ROOT/'trial-046-heater-sharp-r2/contract.json').read_text())['battery_models'][0]['contents']['conversion']
for time in np.arange(initial['time_s'],2000,dt):
 active=np.isnan(hit);tk=T+273.15
 a=p['degradation_rate_per_s']*np.exp(np.clip(p['degradation_activation_j_per_mol']/8.31446261815324*(1/p['degradation_reference_k']-1/tk),-80,80));a=a/(1+p['degradation_access_time_s']*a)
 rate=p['reaction_rate_per_s']*factors*np.exp(np.clip(p['reaction_activation_j_per_mol']/8.31446261815324*(1/p['reaction_reference_k']-1/tk),-80,80))
 difference=np.abs(a-rate);feed=np.exp(-np.minimum(a,rate)*dt)*(-np.expm1(-difference*dt))/np.maximum(difference,1e-300)
 degraded=H*(-np.expm1(-a*dt));newB=B*np.exp(-rate*dt)+p['precursor_yield']*a*H*feed
 reacted=np.maximum(0,B+p['precursor_yield']*degraded-newB);heat=reacted*p['net_heat_j_per_kg']*(1-p['gas_chemical_fraction'])
 boundary=np.interp(min(time,1790),t,shell)+max(0,time-1790)*.1
 g=np.interp(min(time,1790),[a[0] for a in paths],[a[1] for a in paths]);capacity=np.interp(min(time,1790),t,cap)
 newT=T+(g*(boundary-T)*dt+heat)/capacity
 H=np.where(active,H-degraded,H);B=np.where(active,newB,B);hit[active&(newT>=200)]=time+dt;T=np.where(active,np.minimum(newT,200),T)
base=hit[0];delta=hit-base;idx=int(np.nanargmin(np.abs(delta+90)))
report=dict(scope=__doc__,initial_time_s=initial['time_s'],reference_core200_s=float(base),target_relative_advance_s=90.,selected_factor=float(factors[idx]),estimated_relative_change_s=float(delta[idx]),scan=[dict(factor=float(f),core200_s=float(h),relative_s=float(d)) for f,h,d in zip(factors,hit,delta)])
(ROOT/'r2-gain-proposal047.json').write_text(json.dumps(report,indent=2)+'\n');print({k:v for k,v in report.items() if k!='scan'})
