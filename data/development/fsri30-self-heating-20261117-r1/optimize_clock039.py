"""Continuous kinetic proposals on frozen031 boundaries, not fitted trajectories."""
import ctypes
import json
from pathlib import Path
import numpy as np
from scipy.optimize import differential_evolution

ROOT=Path(__file__).resolve().parent
cache=ROOT/'clock-surrogate031-boundaries.npz'
if not cache.exists():
    rows=[]
    for line in (ROOT/'trial-031-short-conductive-pulse/trajectory.jsonl').open():
        r=json.loads(line)
        if 'batteries' in r:rows.append(r)
    t=np.array([r['time_s'] for r in rows]);bath=[];gs=[];caps=[]
    for cell,edge in [('B10',1730.),('B17',2080.)]:
        weights=np.array([.0009191637847482877]*4+[.00024311310398690545]*2)
        ts=np.array([[r['shells_c'][cell+':case:'+f] for f in ['+x','-x','+y','-y','+z','-z']] for r in rows])@weights/weights.sum()
        gt=[];gv=[]
        for r in rows:
            links=[v for k,v in r.get('heat_paths',{}).get('solid_links',{}).items() if k.startswith(cell+' -> '+cell+':case:')]
            if links:gt.append(r['time_s']);gv.append(sum(v['conductance_w_k'] for v in links))
        m=t>edge;ts[m]=np.interp(edge,t,ts)+(.085 if cell=='B10' else 0)*(t[m]-edge)
        g=np.interp(t,gt,gv);g[m]=np.interp(edge,gt,gv)
        c=np.array([r['batteries'][cell]['contents_capacity_j_k'] for r in rows]);c[m]=np.interp(edge,t,c)
        bath.append(ts);gs.append(g);caps.append(c)
    np.savez(cache,t=t,bath=bath,g=gs,cap=caps)
d=np.load(cache);dt=.2;times=np.arange(0,2300,dt)
arrays=[np.ascontiguousarray(np.array([np.interp(times,d['t'],x) for x in d[k]]).T) for k in ['bath','g','cap']]
lib=ctypes.CDLL(str(ROOT/'clock_surrogate.so'));ptr=ctypes.POINTER(ctypes.c_double)
lib.evaluate.argtypes=[ptr,ptr,ptr,ptr,ctypes.c_int,ctypes.c_double,ptr]
def evaluate(p):
    p=np.asarray(p,dtype=float);out=np.zeros(6)
    lib.evaluate(p.ctypes.data_as(ptr),*(a.ctypes.data_as(ptr) for a in arrays),len(times),dt,out.ctypes.data_as(ptr))
    return out
base=np.array([80.,np.log(.54),240.,.445,55.,3.3]);ref=evaluate(base)
history=[]
def objective(p):
    out=evaluate(p);primary=out[0]-ref[0]
    secondary=out[3]-ref[3]+primary
    short=out[1]-ref[1]+primary
    gain=out[4]-ref[4]
    score=(primary/4)**2+((secondary-22)/5)**2+((short-4)/5)**2+(gain/6)**2
    score+=max(0.,out[5]-2.95)**2*1000
    a25=.00012070217496001503*np.exp(p[1])*np.exp(p[0]*1000/8.31446261815324*(1/353.15-1/298.15))
    cold_damage=-np.expm1(-2220*a25/(1+p[2]*a25))
    score+=max(0.,cold_damage-.01)**2*100000
    if len(history)==0 or score<history[-1]['score']:
        history.append(dict(score=float(score),parameters=list(p),delta_primary_s=float(primary),delta_secondary_thermal_s=float(secondary),delta_secondary_ISC_s=float(short),core_gain1740_K=float(gain),cold_power_W=float(out[5]),times=list(out)))
    return score
result=differential_evolution(objective,[(40.,110.),(-2.5,2.),(50.,500.),(.15,.65),(25.,80.),(.2,5.)],popsize=10,maxiter=180,tol=.001,seed=20261118,polish=True,x0=base)
report=dict(scope='Frozen-boundary kinetic proposal. Changed gas, shell and latent feedback omitted. Native fresh replay required; no experimental curve shifts.',baseline=list(ref),best=history[-1],history=history,optimizer_message=str(result.message))
(ROOT/'optimized-clock039.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report['best'],indent=2))
