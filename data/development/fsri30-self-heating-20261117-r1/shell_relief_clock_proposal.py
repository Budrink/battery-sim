"""Frozen-boundary lumped sensitivity, for proposals only; never native qualification."""
import json,itertools
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
raw=[]
for line in (root/'trial-015-availability-pulse/trajectory.jsonl').open():
 try:r=json.loads(line)
 except json.JSONDecodeError:break
 if 'batteries' in r:raw.append(r)
t=np.array([r['time_s'] for r in raw]);bath=[];conductance=[];capacity=[]
for cell,edge in [('B10',1720),('B17',2090)]:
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
settings=np.array([[70000,1.16,1.,300.,.44]]+[[70000,m,g,300.,.44] for m,g in itertools.product(np.arange(.7,1.181,.02),[1.025/.95,1.05/.95,1.075/.95,1.1/.95])])
n=len(settings);dt=.2;R=8.31446261815324
E=settings[:,0,None];mult=settings[:,1,None];gf=settings[:,2,None];tau=settings[:,3,None];threshold=settings[:,4,None]
kref=1.4024370767030104e-6*np.exp((90000-E)/R*(1/343.15-1/413.15))
T=np.full((n,2),25.);H=np.full((n,2),.02);bd=np.zeros((n,2));hit200=np.full((n,2),np.nan);hit53=hit200.copy()
for time in np.arange(0,2300,dt):
 active=np.c_[np.isnan(hit53[:,0]),np.isnan(hit53[:,1])|np.isnan(hit200[:,1])];tk=T+273.15
 a=.00012070217496001503*mult*np.exp(np.clip(80000/R*(1/353.15-1/tk),-80,80));a=a/(1+tau*a)
 b=kref*np.exp(np.clip(E/R*(1/343.15-1/tk),-80,80));difference=np.abs(a-b)
 feed=np.exp(-np.minimum(a,b)*dt)*(-np.expm1(-difference*dt))/np.maximum(difference,1e-300)
 feed=np.where(difference==0,dt*np.exp(-a*dt),feed)
 degraded=H*(-np.expm1(-a*dt));newbd=bd*np.exp(-b*dt)+.9*a*H*feed
 reacted=np.maximum(0,bd+.9*degraded-newbd);heat=reacted*2300000*.74
 boundary=np.array([np.interp(time,t,v) for v in bath])[None,:]
 g=gf*np.array([np.interp(time,t,v) for v in conductance])[None,:]
 cap=np.array([np.interp(time,t,v) for v in capacity])[None,:]
 decay=np.exp(-g*dt/cap);proposed=boundary+(T-boundary)*decay+heat/(g*dt)*(1-decay)
 H=np.where(active,H-degraded,H);bd=np.where(active,newbd,bd);T=np.where(active,proposed,T)
 h=np.isnan(hit53)&((1-H/.02)>=threshold);hit53[h]=time+dt
 h=active&np.isnan(hit200)&(T>=200);hit200[h]=time+dt
results=[]
for i,(e,m,g,tau,d) in enumerate(settings):
 if not np.isfinite(hit53[i,0]) or not np.isfinite(hit53[i,1]) or not np.isfinite(hit200[i,1]):continue
 primary=hit53[i,0]-hit53[0,0]
 # Change in first-burst time approximately shifts subsequent warming boundary.
 sec=hit200[i,1]-hit200[0,1]+primary
 isc=hit53[i,1]-hit53[0,1]+primary
 gap=hit53[i,1]-hit200[i,1]
 score=(primary)**2+((sec+20)/2)**2+((isc+20)/2)**2
 results.append(dict(Ea=e,R1_multiplier=float(m),cold_G_factor=float(g),R1_access_s=float(tau),ISC_onset=float(d),score=float(score),
  B10_damage53_s=float(hit53[i,0]),B17_damage53_s=float(hit53[i,1]),B17_thermal200_s=float(hit200[i,1]),
  delta_B10_s=float(primary),delta_B17_thermal_including_primary_s=float(sec),delta_B17_ISC_including_primary_s=float(isc),chemical_to_ISC_gap_s=float(gap)))
results.sort(key=lambda r:r['score'])
(root/'shell-relief-clock-proposal.json').write_text(json.dumps({'scope':'Conditioned lumped proposal only. Constant shell continuation and scaled conductance; not calibration or numerical qualification. Does not predict changed gas/shell warming or primary tail.', 'baseline':{'B10_damage53_s':float(hit53[0,0]),'B17_damage53_s':float(hit53[0,1]),'B17_thermal200_s':float(hit200[0,1])},'top':results[:30],'all':results},indent=2)+'\n')
print(json.dumps(results[:8],indent=2))
