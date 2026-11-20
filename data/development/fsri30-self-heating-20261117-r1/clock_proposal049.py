import json,numpy as np
from pathlib import Path
from scipy.optimize import brentq
ROOT=Path(__file__).resolve().parent;p=ROOT/'trial-047-preburst-r2-gain';rows=[];paths=[]
for line in (p/'trajectory.jsonl').open():
 r=json.loads(line)
 if 'batteries' not in r:continue
 if 'heat_paths' in r:paths.append((r['time_s'],sum(v['conductance_w_k'] for k,v in r['heat_paths']['solid_links'].items() if k.startswith('B10 -> B10:case:'))))
 r.pop('heat_paths',None);r.pop('valve_pixels',None);r.pop('gas_path_audit',None);rows.append(r)
t=np.array([r['time_s'] for r in rows]);temp=np.array([r['batteries']['B10']['c']+273.15 for r in rows]);shell=np.array([np.mean([r['shells_c']['B10:case:'+f] for f in ['+x','-x','+y','-y']]) for r in rows]);cap=np.array([r['batteries']['B10']['contents_capacity_j_k'] for r in rows]);c=json.loads((p/'contract.json').read_text())['battery_models'][0]['contents']['conversion'];s=np.arange(0,1810,.1);k=c['degradation_rate_per_s']*np.exp(80000/8.31446261815324*(1/353.15-1/np.interp(s,t,temp)))
def integ(tau,f):return np.cumsum(k*f/(1+tau*k*f)*.1)
base=integ(240,1);idx=np.searchsorted(s,1500)
choices=[(240.,1.,1.)]
for f in np.arange(1.1,3.01,.05):
 for r2 in np.arange(.25,1.001,.025):choices.append((240.,f,r2))
tau,rf,r2f=np.array(choices).T;n=len(tau);initial=min(rows,key=lambda r:abs(r['time_s']-1300));b=initial['batteries']['B10'];T=np.full(n,b['c']);H=np.full(n,.02);B=np.zeros(n);hot=np.full(n,np.nan);gate=np.full(n,np.nan);dt=.1
for time in np.arange(0,2000,dt):
 if time<initial['time_s']:T[:]=np.interp(time,t,temp)-273.15
 tk=T+273.15;a=c['degradation_rate_per_s']*rf*np.exp(np.clip(80000/8.31446261815324*(1/353.15-1/tk),-80,80));a=a/(1+tau*a)
 rate=c['reaction_rate_per_s']*r2f*np.exp(np.clip(75000/8.31446261815324*(1/343.15-1/tk),-80,80));d=np.abs(a-rate);feed=np.exp(-np.minimum(a,rate)*dt)*(-np.expm1(-d*dt))/np.maximum(d,1e-300);degraded=H*(-np.expm1(-a*dt));nb=B*np.exp(-rate*dt)+.9*a*H*feed;reacted=np.maximum(0,B+.9*degraded-nb);q=reacted*2300000*.7
 boundary=np.interp(min(time,1750),t,shell)+max(0,time-1750)*.1;g=np.interp(min(time,1750),*[np.array(paths)[:,i] for i in [0,1]]);capacity=np.interp(min(time,1750),t,cap)
 if time>=initial['time_s']:T+=(g*(boundary-T)*dt+q)/capacity
 H-=degraded;B=nb
 hot[np.isnan(hot)&(T>=200)]=time+dt;gate[np.isnan(gate)&(H<=.01)]=time+dt
print('baseline hot gate',hot[0],gate[0]);err=((hot-hot[0])/5)**2+((gate-gate[0]+40)/5)**2
for i in np.argsort(err)[:10]:print(choices[i], 'hot shift',hot[i]-hot[0],'gate shift',gate[i]-gate[0], 'gap',gate[i]-hot[i])
report=dict(scope='Conditional two-stock proposal: fixed047 core temperature before1300, then measured047 shell boundary until1750 and .1K/s extrapolation; access240 unchanged. No latent/gas response, not validation.',baseline_hot200_s=hot[0],baseline_gate_s=gate[0],scan=[dict(access_s=float(a),r1_factor=float(f),r2_factor=float(r),hot200_s=float(h),gate_s=float(g),score=float(e)) for (a,f,r),h,g,e in zip(choices,hot,gate,err)])
(ROOT/'clock-proposal049.json').write_text(json.dumps(report,indent=2)+'\n')
