import json,sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares,lsq_linear
from scipy.linalg import expm
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'scripts'));from fsri30_data import load
root=Path(__file__).resolve().parent;rows=json.loads((root/'trial-045-short-stock-gas-film/analysis-cache.json').read_text())['rows'];r=[x for x in rows if x['time_s']<=1450];t=np.array([x['time_s'] for x in r]);s=np.array([x['shells_c']['B10:case:+x']-25 for x in r]);b=np.array([x['batteries']['B10']['c']-25 for x in r]);p=np.array([x['heaters']['fsri-film-ramp']['power_w'] for x in r]);grid=np.arange(0,1451.,5.);y=np.array([np.interp(grid,t,s),np.interp(grid,t,b)]).T;power=np.interp(grid,t,p)
# Two positive finite thermal stores. Fit response to the actual heater power.
def simulate(q,power):
 cs,cc,g,hs,hc=np.exp(q);A=np.array([[-(g+hs)/cs,g/cs],[g/cc,-(g+hc)/cc]]);M=expm(A*5);B=np.linalg.solve(A,(M-np.eye(2)))@np.array([1/cs,0]);z=np.zeros(2);out=[z.copy()]
 for i in range(len(grid)-1):
  z=M@z+B*(power[i]+power[i+1])*.5;out.append(z.copy())
 return np.array(out)
f=least_squares(lambda q:((simulate(q,power)-y)*[1,.5]).ravel(),np.log([3.2,35.6,.1,.03,.001]),bounds=(np.log([.2,10,.001,.00001,.000001]),np.log([20,80,2,.5,.1])),max_nfev=100)
print('lump',np.exp(f.x),'fitRMSE',np.sqrt(np.mean((simulate(f.x,power)-y)**2,axis=0)))
cs,cc,g,hs,hc=np.exp(f.x)
e,_=load();target=np.interp(grid,e['time_s'],e['T5_k'])-298.15
# Heater starts only when target exceeds measured surface; fixed .1 K/s ramp.
def controlled(q):
 offset,gain=q;z=np.zeros(2);out=[z.copy()];A=np.array([[-(g+hs+gain)/cs,g/cs],[g/cc,-(g+hc)/cc]]);M=expm(A*5);B=np.linalg.solve(A,(M-np.eye(2)))@np.array([1/cs,0]);Aoff=np.array([[-(g+hs)/cs,g/cs],[g/cc,-(g+hc)/cc]]);Moff=expm(Aoff*5)
 for time in grid[:-1]:
  setpoint=offset+.1*(time+2.5)
  if setpoint>z[0]:z=M@z+B*gain*setpoint
  else:z=Moff@z
  out.append(z.copy())
 return np.array(out)
fit=least_squares(lambda q:(controlled(q)[:,0]-target),[-15,.6],bounds=([-30,.1],[0,2]),max_nfev=100)
print('HEATER offset_C/gain',fit.x,'rmse surrogate',np.sqrt(np.mean((controlled(fit.x)[:,0]-target)**2)))
for at in [300,600,1000,1400]:
 i=int(at/5);print(at,'predict',controlled(fit.x)[i,0]+25,'reference',target[i]+25)
report=dict(scope='Two finite-store proposal fitted to native045 cold response, not new physics or a fitted trajectory. Fixed physical ramp .1K/s, no experimental time shift.',thermal_fit_parameters=dict(zip(['Cs','Cc','G','Hs','Hc'],np.exp(f.x))),thermal_fit_rmse_K=list(np.sqrt(np.mean((simulate(f.x,power)-y)**2,axis=0))),heater_initial_temperature_K=float(298.15+fit.x[0]),heater_gain_W_K=float(fit.x[1]),surrogate_reference_rmse_K=float(np.sqrt(np.mean((controlled(fit.x)[:,0]-target)**2))))
(root/'heater-proposal046.json').write_text(json.dumps(report,indent=2)+'\n')
