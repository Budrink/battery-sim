"""Conditioned lumped proposal only. Native fresh CUDA must evaluate every candidate.

Use the archived shell boundary to estimate sensitivity of internal warming.
No computed trajectory here is a calibration result or a replacement for CUDA.
"""
import itertools
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
repo=root.parents[2]
path=repo/'data/development/fsri30-hybrid-calibration-20261116-r1/trial-076-radial-gas-partition/trajectory.jsonl'
rows=[]
for line in path.open():
    r=json.loads(line)
    if 'batteries' in r: rows.append(r)
t=np.array([r['time_s'] for r in rows])
ids=['B10','B17']
sources=[]
conductances=[]
for cell in ids:
    face=['+x','-x','+y','-y','+z','-z']
    weights=np.array([.0009191637847482877]*4+[.00024311310398690545]*2)
    ts=np.array([[r['shells_c'][cell+':case:'+f] for f in face] for r in rows])@weights/weights.sum()
    gt=[];gv=[]
    for r in rows:
        links=r.get('heat_paths',{}).get('solid_links',{})
        relevant=[v for k,v in links.items() if k.startswith(cell+' -> '+cell+':case:')]
        if relevant:
            gt.append(r['time_s']);gv.append(sum(v['conductance_w_k'] for v in relevant))
    # Remove the recorded burst as a boundary forcing; continue the slow ramp.
    edge=1700 if cell=='B10' else 2100
    anchor=float(np.interp(edge,t,ts));mask=t>edge
    ts[mask]=anchor+(.084 if cell=='B10' else 0.)*(t[mask]-edge)
    sources.append(ts)
    conductances.append(np.interp(t,gt,gv,left=gv[0]))
    conductances[-1][mask]=float(np.interp(edge,gt,gv))

settings=np.array(list(itertools.product([.55,.65,.75,.85,1.], [.7,1.,1.4,2.], [1000.,2000.,3000.,5000.,9000.,15000.,25000.])))
n=len(settings);dt=.1
temp=np.full((n,2),25.)
healthy=np.full((n,2),.02);bd=np.zeros((n,2));gross=np.zeros((n,2))
cross200=np.full((n,2),np.nan);damage200=np.full((n,2),np.nan)
cross53=np.full((n,2),np.nan)
factors=settings[:,0,None];r1mult=settings[:,1,None];r2mult=settings[:,2,None]
for time in np.arange(0,2250,dt):
    active=np.isnan(cross200)
    tk=temp+273.15
    r=.00012070217496001503*r1mult*np.exp(np.clip(80000/8.314462618*(1/353.15-1/tk),-80,80))
    r=r/(1+240*r)
    b=1.475606429903461e-11*r2mult*np.exp(np.clip(151059.85062349754/8.314462618*(1/343.15-1/tk),-80,80))
    difference=np.abs(r-b)
    feed=np.exp(-np.minimum(r,b)*dt)*(-np.expm1(-difference*dt))/np.maximum(difference,1e-300)
    feed=np.where(difference==0,dt*np.exp(-r*dt),feed)
    degraded=healthy*(-np.expm1(-r*dt))
    newbd=bd*np.exp(-b*dt)+.9*r*healthy*feed
    reacted=np.maximum(0,bd+.9*degraded-newbd)
    heat=reacted*2300000*.74
    boundary=np.array([np.interp(time,t,s) for s in sources])[None,:]
    g=factors*np.array([np.interp(time,t,s) for s in conductances])[None,:]
    decay=np.exp(-g*dt/35.4)
    proposed=boundary+(temp-boundary)*decay+heat/(g*dt)*(1-decay)
    healthy=np.where(active,healthy-degraded,healthy)
    bd=np.where(active,newbd,bd);temp=np.where(active,proposed,temp);gross+=np.where(active,heat,0)
    damage=1-healthy/.02
    hit53=np.isnan(cross53)&(damage>=.53);cross53[hit53]=time+dt
    hit=active&(temp>=200);cross200[hit]=time+dt;damage200[hit]=damage[hit]

result=[]
for i,(factor,r1,r2) in enumerate(settings):
    if not np.all(np.isfinite(cross200[i])):continue
    # Ranking of thermal onset only; ISC clock still needs inspection.
    error=float(np.sum((cross200[i]-[1758,2128])**2))
    result.append(dict(contact_G0_factor=float(factor),R1_multiplier=float(r1),R2_multiplier=float(r2),
        thermal200_s=cross200[i].tolist(),damage_at_200=damage200[i].tolist(),
        damage53_s=[float(x) if np.isfinite(x) else None for x in cross53[i]],
        local_chemical_J_to200=gross[i].tolist(),ranking_error=error))
result.sort(key=lambda x:x['ranking_error'])
out={'scope':'Conditioned approximate proposal; no ISC heat, imposed archived shell boundary, constant capacity. Not fresh calibration or validation.',
     'top':result[:15], 'all':result}
(root/'proposals.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out['top'][:6],indent=2))
