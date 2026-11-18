"""Raw physical-time comparison; candidate diagnostics, never temperature/time alignment."""
import json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parents[2]/'scripts'))
from fsri30_data import load
exp,_=load()
fig,axes=plt.subplots(3,1,figsize=(12,10))
for ax,key in zip(axes,['T5_k','T4_k','T4_k']):ax.plot(exp['time_s'],exp[key]-273.15,c='black',label='Experiment '+key[:2],lw=1)
for prefix,color in [('trial-012','#c37f7f'),('trial-017','#4076b2'),('trial-019','#33945b')]:
 paths=list(root.glob(prefix+'*/trajectory.jsonl'))
 if not paths:continue
 path=paths[0];rows=[]
 cache=path.parent/'analysis-cache.json'
 if cache.exists():
  obj=json.loads(cache.read_text());st=path.stat()
  if obj['stamp']==[st.st_size,st.st_mtime_ns]:rows=obj['rows']
 if not rows:
  for line in path.open():
   try:q=json.loads(line)
   except json.JSONDecodeError:break
   if 'batteries'in q:rows.append({'time_s':q['time_s'],'shells_c':q['shells_c']})
 t=np.array([x['time_s'] for x in rows])
 for ax,cell in zip(axes,['B10','B17','B17']):ax.plot(t,[x['shells_c'][cell+':case:+x'] for x in rows],color=color,label=prefix+' '+cell+' shell +x',lw=1)
for ax,limits in zip(axes,[(1700,2220),(1740,2110),(2090,2220)]):
 ax.set_xlim(*limits);ax.set_ylabel('Temperature, C');ax.grid(alpha=.25);ax.legend(fontsize=8);ax.set_xlabel('Original physical time, s')
axes[1].set_ylim(20,260)
fig.suptitle('FSRI30: rejected012, cooler017, current019. Sensor mapping provisional; candidates only.')
fig.tight_layout();fig.savefig(root/'overheating-comparison.png',dpi=150)
