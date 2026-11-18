import json
from pathlib import Path
import numpy as np
r=Path(__file__).resolve().parent
paths={'076':r.parent/'fsri30-hybrid-calibration-20261116-r1/trial-076-radial-gas-partition/trajectory.jsonl'}
paths.update({p.name:p/'trajectory.jsonl' for p in r.glob('trial-*') if p.name[:9] in ['trial-006','trial-011','trial-012']})
out={}
for name,p in paths.items():
 rows=[]
 for line in p.open():
  a=json.loads(line)
  if 'heat_paths' not in a:continue
  t=a['time_s']
  if t<1750 or t>1990:continue
  h=a['heat_paths'];v={'t':t,'cells':{}}
  for cell in ['B10','B17']:
   b=a['batteries'][cell];films={k.split(':')[-1]:s for k,s in h['gas_films'].items() if k.startswith(cell+':case:')};links={k.split(':')[-1]:s for k,s in h['solid_links'].items() if k.startswith(cell+' -> ')}
   v['cells'][cell]={'shell_C':a['shells_c'][cell+':case:+x'],'core_C':b['c'],'R2_J':b['R2_j'],'ISC_J':b['internal_short_j'],'core_stored_J':b['contents_stored_j'],'shell_stored_relative_J':sum(s['reference_capacity_j_k']*s['c'] for k,ls in h['shell_volumes'].items() if k.startswith(cell+':case:') for s in ls),'film_net_W':sum(s['power_into_solid_w_snapshot'] for s in films.values()),'core_to_shell_W':sum(s['power_a_to_b_w_snapshot'] for s in links.values()),'films':films,'links':links,'shells_C':{k.split(':')[-1]:s for k,s in a['shells_c'].items() if k.startswith(cell+':case:')}}
  rows.append(v)
 if not rows:continue
 t=np.array([a['t'] for a in rows]);o={'snapshots':{str(at):min(rows,key=lambda x:abs(x['t']-at)) for at in [1800,1900,1950]},'window_1800_1950':{}}
 for cell in ['B10','B17']:
  ts=np.r_[1800,t[(t>1800)&(t<1950)],1950];z={}
  for k in ['R2_J','ISC_J','core_stored_J','shell_stored_relative_J']:
   v=np.interp([1800,1950],t,[a['cells'][cell][k] for a in rows]);z[k+'_delta']=float(v[1]-v[0])
  for k in ['film_net_W','core_to_shell_W','shell_C','core_C']:
   z[k+'_sampled_mean']=float(np.trapz(np.interp(ts,t,[a['cells'][cell][k] for a in rows]),ts)/150)
  o['window_1800_1950'][cell]=z
 out[name]=o
(r/'shell-heat-audit.json').write_text(json.dumps({'scope':'Source increments exact from cumulative ledgers. Transport integrals approximate from sampled powers; not independent energy closure. No fitted sensor scaling.','trials':out},indent=2)+'\n')
for n,a in out.items():
 print(n,json.dumps(a['window_1800_1950']))
 for at in ['1900','1950']:
  q=a['snapshots'][at];print(at,{c:{k:round(v,3) for k,v in s.items() if isinstance(v,(int,float))} for c,s in q['cells'].items()})
