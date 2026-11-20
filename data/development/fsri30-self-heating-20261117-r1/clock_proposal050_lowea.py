"""Two-cell conditional proposal, NOT qualification: observed049 shell until
1750/2030s then .1K/s/constant boundary. No changed gas/latent feedback.
Finite R1/R2 stocks, no ISC energy before its first crossing.
"""
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;p=ROOT/'trial-049-preburst-access';rows=json.loads((p/'analysis-cache.json').read_text())['rows'];paths={'B10':[],'B17':[]}
for line in (p/'trajectory.jsonl').open():
 r=json.loads(line)
 if 'heat_paths' not in r:continue
 for cell in paths:paths[cell].append((r['time_s'],sum(v['conductance_w_k'] for k,v in r['heat_paths']['solid_links'].items() if k.startswith(cell+' -> '+cell+':case:'))))
law=json.loads((p/'contract.json').read_text())['battery_models'][0]['contents']['conversion'];t=np.array([r['time_s'] for r in rows]);choices=[(1.,75000.,1.,.5)]
for f in np.arange(1.1,4.91,.4):
 for ea in [35000.,45000.,55000.,65000.,75000.]:
  for r2 in np.arange(.1,1.001,.1):
   for gate in [.55,.60,.65]:choices.append((float(f),ea,float(r2),gate))
f,ea,rf,gate=np.array(choices).T;n=len(f);results={};dt=.25;s=np.arange(0,2300,dt)
# rf is rate ratio at170C; all rates are normalized consistently.
reference=law['reaction_rate_per_s']*rf*np.exp((75000-ea)/8.31446261815324*(1/343.15-1/443.15))
for cell,start,cut,ramp in [('B10',1300,1750,.1),('B17',1760,2030,0)]:
 temperature=np.interp(s,t,[r['batteries'][cell]['c'] for r in rows]);shell=np.array([np.mean([r['shells_c'][cell+':case:'+face] for face in ['+x','-x','+y','-y']]) for r in rows]);boundary=np.interp(np.minimum(s,cut),t,shell)+np.maximum(0,s-cut)*ramp;cap=np.interp(np.minimum(s,cut),t,[r['batteries'][cell]['contents_capacity_j_k'] for r in rows]);g=np.interp(np.minimum(s,cut),*[np.array(paths[cell])[:,i] for i in [0,1]])
 T=np.full(n,25.);H=np.full(n,.02);B=np.zeros(n);hot=np.full(n,np.nan);hit=np.full(n,np.nan)
 for i,time in enumerate(s):
  if time<start:T[:]=temperature[i]
  tk=T+273.15;a=law['degradation_rate_per_s']*f*np.exp(np.clip(80000/8.31446261815324*(1/353.15-1/tk),-80,80));a=a/(1+240*a)
  rate=reference*np.exp(np.clip(ea/8.31446261815324*(1/343.15-1/tk),-80,80));d=np.abs(a-rate);feed=np.exp(-np.minimum(a,rate)*dt)*(-np.expm1(-d*dt))/np.maximum(d,1e-300);degraded=H*(-np.expm1(-a*dt));nb=B*np.exp(-rate*dt)+.9*a*H*feed;reacted=np.maximum(0,B+.9*degraded-nb);q=reacted*2300000*.7
  if time>=start:T+=(g[i]*(boundary[i]-T)*dt+q)/cap[i]
  H-=degraded;B=nb;hot[np.isnan(hot)&(T>=200)]=time+dt;hit[np.isnan(hit)&(H<=.02*(1-gate))]=time+dt
 results[cell]=(hot,hit)
print('baselines',[(k,float(v[0][0]),float(v[1][0])) for k,v in results.items()])
a,b=results['B10'];c,d=results['B17'];score=((a-a[0])/10)**2+((b-b[0])/8)**2+((c-c[0]-55)/12)**2+((d-d[0]+10)/10)**2
score[0]=1e9
scan=[dict(r1_factor=x[0],activation=x[1],r2_pivot170_factor=x[2],gate=x[3],r2_reference=float(ref),B10_hot_shift=float(aa-a[0]),B10_gate_shift=float(bb-b[0]),B17_hot_shift=float(cc-c[0]),B17_gate_shift=float(dd-d[0]),score=float(e)) for x,ref,aa,bb,cc,dd,e in zip(choices,reference,a,b,c,d,score)]
for i in np.argsort(score)[:8]:print(scan[i])
(ROOT/'clock-proposal050-lowea.json').write_text(json.dumps(dict(scope=__doc__,scan=scan),indent=2)+'\n')
