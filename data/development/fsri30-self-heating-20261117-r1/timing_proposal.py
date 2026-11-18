"""Frozen-boundary lumped sensitivity, for proposals only; never native qualification."""
import json,itertools
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
raw=[]
for line in (root/'trial-006-clock-contact-pulse/trajectory.jsonl').open():
 r=json.loads(line)
 if 'batteries' in r:raw.append(r)
t=np.array([r['time_s'] for r in raw]);bath=[];conductance=[];capacity=[]
for cell,edge in [('B10',1720),('B17',2040)]:
 weights=np.array([.0009191637847482877]*4+[.00024311310398690545]*2)
 faces=['+x','-x','+y','-y','+z','-z']
 ts=np.array([[r['shells_c'][cell+':case:'+f] for f in faces] for r in raw])@weights/weights.sum()
 gt=[];gv=[]
 for r in raw:
  relevant=[v for k,v in r.get('heat_paths',{}).get('solid_links',{}).items() if k.startswith(cell+' -> '+cell+':case:')]
  if relevant:gt.append(r['time_s']);gv.append(sum(v['conductance_w_k'] for v in relevant))
 anchor=np.interp(edge,t,ts);mask=t>edge
 ts[mask]=anchor+(.085 if cell=='B10' else 0)*(t[mask]-edge)
 bath.append(ts)
 g=np.interp(t,gt,gv);g[mask]=np.interp(edge,gt,gv);conductance.append(g)
 cap=np.array([r['batteries'][cell]['contents_capacity_j_k'] for r in raw]);cap[mask]=np.interp(edge,t,cap);capacity.append(cap)
settings=np.array(list(itertools.product([90000,80000,70000,60000,50000],[1.44,1.40,1.36,1.32,1.28])))
n=len(settings);dt=.1;R=8.31446261815324
E=settings[:,0,None];mult=settings[:,1,None]
kref=1.4024370767030104e-6*np.exp((90000-E)/R*(1/343.15-1/413.15))
T=np.full((n,2),25.);H=np.full((n,2),.02);bd=np.zeros((n,2));hit200=np.full((n,2),np.nan);hit53=hit200.copy()
for time in np.arange(0,2250,dt):
 active=np.isnan(hit200);tk=T+273.15
 a=.00012070217496001503*mult*np.exp(np.clip(80000/R*(1/353.15-1/tk),-80,80));a=a/(1+240*a)
 b=kref*np.exp(np.clip(E/R*(1/343.15-1/tk),-80,80));difference=np.abs(a-b)
 feed=np.exp(-np.minimum(a,b)*dt)*(-np.expm1(-difference*dt))/np.maximum(difference,1e-300)
 feed=np.where(difference==0,dt*np.exp(-a*dt),feed)
 degraded=H*(-np.expm1(-a*dt));newbd=bd*np.exp(-b*dt)+.9*a*H*feed
 reacted=np.maximum(0,bd+.9*degraded-newbd);heat=reacted*2300000*.74
 boundary=np.array([np.interp(time,t,v) for v in bath])[None,:]
 g=np.array([np.interp(time,t,v) for v in conductance])[None,:]
 cap=np.array([np.interp(time,t,v) for v in capacity])[None,:]
 decay=np.exp(-g*dt/cap);proposed=boundary+(T-boundary)*decay+heat/(g*dt)*(1-decay)
 H=np.where(active,H-degraded,H);bd=np.where(active,newbd,bd);T=np.where(active,proposed,T)
 h=np.isnan(hit53)&((1-H/.02)>=.53);hit53[h]=time+dt
 h=active&(T>=200);hit200[h]=time+dt
baseline=0;results=[]
for i,(e,m) in enumerate(settings):
 results.append(dict(Ea=e,R1_multiplier=m,R2_reference_rate=float(kref[i,0]),
  B10_damage53_s=float(hit53[i,0]) if np.isfinite(hit53[i,0]) else None,
  B17_thermal200_s=float(hit200[i,1]) if np.isfinite(hit200[i,1]) else None,
  delta_B10_s=float(hit53[i,0]-hit53[baseline,0]),delta_B17_s=float(hit200[i,1]-hit200[baseline,1])))
(root/'timing-proposal.json').write_text(json.dumps({'scope':__doc__,'baseline':results[0],'results':results},indent=2)+'\n')
print(json.dumps(results,indent=2))
