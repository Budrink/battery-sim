"""Conditional two-cell clock sensitivity, not a CUDA fit or validation.

Vary access time and gate jointly, preserving all finite inventories and thermal paths.
Measured core history before1300/1760; measured shell until1755/2050,
then ramp/constant continuation. No changed gas or latent feedback.
Unlike050's scan, include the unchanged gate rather than only higher gates.
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
seed = ROOT / 'trial-052-thermal-throughput'
rows = json.loads((seed/'analysis-cache.json').read_text())['rows']
t = np.array([r['time_s'] for r in rows])
paths = {'B10': [], 'B17': []}
for line in (seed/'trajectory.jsonl').open():
    r = json.loads(line)
    if 'heat_paths' not in r:
        continue
    for cell in paths:
        paths[cell].append((r['time_s'], sum(v['conductance_w_k']
            for k,v in r['heat_paths']['solid_links'].items()
            if k.startswith(cell+' -> '+cell+':case:'))))
law = json.loads((seed/'contract.json').read_text())['battery_models'][0]['contents']['conversion']
choices = [(1.,1.,240.,.5,75000.)] + [(float(a),float(b),tau,gate,ea) for tau,gate in [(120.,.65),(120.,.7),(120.,.75),(180.,.65)] for ea in [35000.,45000.,55000.,65000.] for a in np.arange(.8,3.21,.2) for b in np.arange(.3,1.101,.1)]
f,rf,tau,gate,ea = np.array(choices).T
reference=law['reaction_rate_per_s']*rf*np.exp((75000-ea)/8.31446261815324*(1/343.15-1/443.15))
n = len(f); dt=.25; grid=np.arange(0,2300,dt); results={}
for cell,start,cut,ramp in [('B10',1300,1755,.1),('B17',1760,2050,0)]:
    measured_core=np.interp(grid,t,[r['batteries'][cell]['c'] for r in rows])
    shell=np.array([np.mean([r['shells_c'][cell+':case:'+face]
        for face in ['+x','-x','+y','-y']]) for r in rows])
    boundary=np.interp(np.minimum(grid,cut),t,shell)+np.maximum(0,grid-cut)*ramp
    cap=np.interp(np.minimum(grid,cut),t,[r['batteries'][cell]['contents_capacity_j_k'] for r in rows])
    path=np.array(paths[cell]); g=np.interp(np.minimum(grid,cut),path[:,0],path[:,1])
    T=np.full(n,25.); H=np.full(n,.02); B=np.zeros(n)
    hot=np.full(n,np.nan); hit=np.full(n,np.nan); preburst=None
    for i,time in enumerate(grid):
        if time<start:
            T[:]=measured_core[i]
        tk=T+273.15
        a=law['degradation_rate_per_s']*f*np.exp(np.clip(80000/8.31446261815324*(1/353.15-1/tk),-80,80))
        a=a/(1+tau*a)
        rate=reference*np.exp(np.clip(ea/8.31446261815324*(1/343.15-1/tk),-80,80))
        d=np.abs(a-rate)
        feed=np.exp(-np.minimum(a,rate)*dt)*(-np.expm1(-d*dt))/np.maximum(d,1e-300)
        feed=np.where(d==0,dt*np.exp(-a*dt),feed)
        degraded=H*(-np.expm1(-a*dt))
        nb=B*np.exp(-rate*dt)+.9*a*H*feed
        reacted=np.maximum(0,B+.9*degraded-nb)
        if time>=start:
            T+=(g[i]*(boundary[i]-T)*dt+reacted*2300000*.7)/cap[i]
        H-=degraded; B=nb
        hot[np.isnan(hot)&(T>=200)]=time+dt
        hit[np.isnan(hit)&(H<=.02*(1-gate))]=time+dt
        if time==1740: preburst=T.copy()
    results[cell]=(hot,hit,preburst)
a,b,pre=results['B10']; c,d,_=results['B17']
# Relative targets: preserve B10; delay B17 chemical acceleration40s and
# advance electrical onset20s to remove the observed chemical shoulder.
score=((a-a[0])/10)**2+((b-b[0])/7)**2+((c-c[0]-40)/10)**2+((d-d[0]+20)/8)**2
scan=[dict(R1_factor=x[0],R2_factor=x[1],access_s=x[2],gate=x[3],R2_activation_J_mol=x[4],score=float(e),
    B10_hot_shift_s=float(aa-a[0]),B10_gate_shift_s=float(bb-b[0]),
    B17_hot_shift_s=float(cc-c[0]),B17_gate_shift_s=float(dd-d[0]),
    B10_core1740_change_K=float(pp-pre[0]))
    for x,e,aa,bb,cc,dd,pp in zip(choices,score,a,b,c,d,pre)]
order=np.argsort(np.where(np.isfinite(score),score,np.inf))
report=dict(scope=__doc__,seed=seed.name,baseline={cell:dict(core200_s=float(v[0][0]),
    gate50_s=float(v[1][0])) for cell,v in results.items()},top=[scan[i] for i in order[:20]],scan=scan)
(ROOT/'clock-alignment053-lowea.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:report[k] for k in ['baseline','top']},indent=2))
