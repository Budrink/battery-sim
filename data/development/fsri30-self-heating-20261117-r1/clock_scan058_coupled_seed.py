"""Conditional finite-stock R1/R2 clock screen. Not a fresh trajectory or validation.

Observed preheat/core and thermal boundaries from056; candidate gate/access rescaling. No added chemical/electrical energy.
Scan redistribution between initial accessible charge and later access, preserving finite charge.
"""
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
seed=ROOT/'trial-057-moderate-retained-transfer'
rows=json.loads((seed/'analysis-cache.json').read_text())['rows'];t=np.array([r['time_s'] for r in rows])
paths={'B10':[],'B17':[]}
for line in (seed/'trajectory.jsonl').open():
 r=json.loads(line)
 if 'heat_paths' not in r:continue
 for cell in paths:paths[cell].append((r['time_s'],sum(v['conductance_w_k'] for k,v in r['heat_paths']['solid_links'].items() if k.startswith(cell+' -> '+cell+':case:'))))
law=json.loads((seed/'contract.json').read_text())['battery_models'][0]['contents']['conversion']
choices=[(80000.,240.,.45,1.,1.,45000.)]+[(80000.,240./f*tf,gate,f,rf,45000.) for gate in [.50,.55,.60,.65,.70] for tf in [.8,1.,1.2] for f in np.geomspace(1.,2.8,20) for rf in np.geomspace(.35,1.,16)]
ea,tau,gate,f,rf,ea2=np.array(choices).T
ref2=law['reaction_rate_per_s']*rf
n=len(f);dt=.5;grid=np.arange(0,2300,dt);results={}
# Factor is specified at170C; preserve physical Arrhenius normalization.
ref1=law['degradation_rate_per_s']*f*np.exp((80000-ea)/8.31446261815324*(1/353.15-1/443.15))
for cell,start,cut,ramp in [('B10',1300,1755,.1),('B17',1760,2050,0)]:
 measured_core=np.interp(grid,t,[r['batteries'][cell]['c'] for r in rows])
 shell=np.array([np.mean([r['shells_c'][cell+':case:'+face] for face in ['+x','-x','+y','-y']]) for r in rows])
 boundary=np.interp(np.minimum(grid,cut),t,shell)+np.maximum(0,grid-cut)*ramp
 cap=np.interp(np.minimum(grid,cut),t,[r['batteries'][cell]['contents_capacity_j_k'] for r in rows])
 path=np.array(paths[cell]);g=np.interp(np.minimum(grid,cut),path[:,0],path[:,1])
 T=np.full(n,25.);H=np.full(n,.02);B=np.zeros(n);heat=np.zeros(n)
 hot=np.full(n,np.nan);hit=np.full(n,np.nan);qhit=np.full(n,np.nan);thit=np.full(n,np.nan)
 for i,time in enumerate(grid):
  if time<start:T[:]=measured_core[i]
  tk=T+273.15
  a=ref1*np.exp(np.clip(ea/8.31446261815324*(1/353.15-1/tk),-80,80));a=a/(1+tau*a)
  rate=ref2*np.exp(np.clip(ea2/8.31446261815324*(1/343.15-1/tk),-80,80))
  d=np.abs(a-rate);feed=np.exp(-np.minimum(a,rate)*dt)*(-np.expm1(-d*dt))/np.maximum(d,1e-300);feed=np.where(d==0,dt*np.exp(-a*dt),feed)
  degraded=H*(-np.expm1(-a*dt));nb=B*np.exp(-rate*dt)+.9*a*H*feed;reacted=np.maximum(0,B+.9*degraded-nb)
  q=reacted*2300000*.7;heat+=q
  if time>=start:T+=(g[i]*(boundary[i]-T)*dt+q)/cap[i]
  H-=degraded;B=nb
  hot[np.isnan(hot)&(T>=200)]=time+dt
  new=np.isnan(hit)&(H<=.02*(1-gate));hit[new]=time+dt;qhit[new]=heat[new];thit[new]=T[new]
 results[cell]=(hot,hit,qhit,thit)
a,b,q1,T1=results['B10'];c,d,q2,T2=results['B17']
score=((b-b[0])/6)**2+((d-d[0]-18)/8)**2+(np.maximum(0,T2-300)/40)**2+(np.maximum(0,T1-260)/40)**2+((a-a[0])/20)**2+(np.maximum(0,q2-7500)/2500)**2
order=np.argsort(np.where(np.isfinite(score),score,np.inf))
scan=[dict(Ea1_J_mol=x[0],access_s=x[1],gate=x[2],R1_factor_at170=x[3],R2_factor_at165=x[4],Ea2_J_mol=x[5],R2_reference_per_s=float(ref2[i]),R1_reference_per_s=float(ref1[i]),score=float(score[i]),B10_hot_shift_s=float(a[i]-a[0]),B10_gate_shift_s=float(b[i]-b[0]),B17_hot_shift_s=float(c[i]-c[0]),B17_gate_shift_s=float(d[i]-d[0]),B10_preISC_R2_J=float(q1[i]),B17_preISC_R2_J=float(q2[i]),B10_gate_C=float(T1[i]),B17_gate_C=float(T2[i])) for i,x in enumerate(choices)]
report=dict(scope=__doc__,seed=seed.name,baseline={k:dict(hot_s=float(v[0][0]),gate_s=float(v[1][0]),preISC_R2_J=float(v[2][0])) for k,v in results.items()},top=[scan[i] for i in order[:30]],scan=scan)
(ROOT/'clock-scan058-coupled-seed.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report[k] for k in ['baseline','top']},indent=2))
