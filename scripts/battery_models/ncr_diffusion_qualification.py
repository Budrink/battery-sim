"""Qualify isolated numerical and electrical ledgers; not experimental fit."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp

from .charge_diffusion import potential,cutoff,trajectory,energy_account,EPS
from .sources import save,digest


def run(fitted,output):
    output.mkdir(parents=True,exist_ok=False)
    common=json.loads((fitted/'frozen-common.json').read_text())
    if common['eps']!=EPS:raise ValueError('Constitutive regularization changed')
    reports=json.loads((fitted/'report.json').read_text());selected=[]
    for cell in ('2_117','2_079','2_118','2_081'):
        rows=[r for r in reports if r['cell']==cell and r['repeat']==0]
        selected.extend([rows[0],rows[-1]])
    rows=[]
    for r in selected:
        q=r['q_ah'];f=r['surface_fraction'];tau=r['tau_s'];r0=r['r0_ohm'];rf=r['fast_r_ohm'];z0=r['initial_soc'];i=-3.35
        ocv=common['ocv_parameters'];event=cutoff(i,z0,q,f,tau,r0,rf,ocv)
        if event['event']!='voltage_cutoff':raise ValueError('No electrical cutoff')
        # Integrate only up to a small margin beyond the predicted event;
        # event root is independently located by SciPy's dense ODE solution.
        def rhs(t,y):
            d=y[0]-y[1]
            return [i/(3600*q*f)-(1-f)*d/tau,f*d/tau,(i*rf-y[2])/3]
        def stop(t,y):
            # Linear continuation solely lets the event solver bracket if a
            # trial RK stage crosses domain; the accepted event is physical.
            z=np.clip(y[0],0.,1.);slope=ocv[1]+ocv[2]/(z+EPS)+ocv[3]/(1-z+EPS)
            return float(potential(z,ocv)+(y[0]-z)*slope+i*r0+y[2]-2.5)
        stop.terminal=True;stop.direction=-1
        sol=solve_ivp(rhs,(0,event['seconds']+1.),[z0,z0,0.],events=stop,rtol=1e-11,atol=1e-13,max_step=2.)
        if not sol.success or len(sol.t_events[0])!=1:raise ValueError('Independent ODE failed')
        difference=abs(sol.t_events[0][0]-event['seconds'])
        state=trajectory([event['seconds'],event['seconds']+1800],i,event['seconds'],z0,q,f,tau,r0,rf)
        account=energy_account(i,event['seconds'],1800.,z0,q,f,tau,r0,rf,ocv)
        rows.append(dict(cell=r['cell'],day=r['day'],ode_cutoff_difference_s=float(difference),
            charge_change_on_rest_ah=float(np.ptp(state['charge_ah'])),
            partition_residual=float(np.max(abs(f*state['surface']+(1-f)*state['bulk']-state['mean']))),energy=account))
    qualified=all(r['ode_cutoff_difference_s']<1e-5 and r['charge_change_on_rest_ah']==0 and
        r['partition_residual']<1e-12 and abs(r['energy']['residual_j'])<1e-5 and
        min(r['energy'][k] for k in ('ohmic_heat_j','diffusion_heat_j','fast_heat_j'))>=0 for r in rows)
    save(output/'report.json',dict(qualified_offline=qualified,native_cuda_qualified=False,
        input=fitted.as_posix(),input_sha256=digest(fitted/'frozen-common.json'),rows=rows,
        scope='Analytical vs independent ODE CC cutoff; charge and energy conservation. Not experimental transfer qualification.'))
    print(json.dumps(dict(qualified_offline=qualified,max_time_error_s=max(r['ode_cutoff_difference_s'] for r in rows),
        max_energy_error_j=max(abs(r['energy']['residual_j']) for r in rows))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('fitted',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();run(a.fitted,a.output)
