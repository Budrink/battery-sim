"""Conditional NCR aging replay with a conservative slow accessibility state.

Two exposed cells fit, two others check. Measured loads drive continuous
states; later capacity measurements never update either state. No native
solver installation or closed electrical/thermal qualification is implied.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.integrate import solve_ivp

from .reversible_access import history as access_history
from .sources import save,digest
from .state_aging_pair import CELLS,extract,load_case

PREVIOUS=Path('data/calibration/model-ncr-state-rate-20261120-r2')


def weighted_exposure(case,beta,absolute=False):
    """Second-order within-bin voltage quadrature, no fitted correction."""
    weights=np.exp(beta*(case['voltage']-3.7))
    result=case['absolute_dose' if absolute else 'dose']@weights
    prefix='absolute' if absolute else 'positive'
    if prefix+'_m1' in case:
        result+=beta*(case[prefix+'_m1']@weights)+(.5*beta*beta)*(case[prefix+'_m2']@weights)
    if np.any(result<0):raise ValueError('Negative weighted physical exposure')
    return result


def simulate(p,case,reversible=True,subdivisions=1):
    a,b,d0=np.exp(p[:3]);beta=float(p[3])
    kappa,tau=np.exp(p[4:6]) if reversible else (0.,1.)
    positive=weighted_exposure(case,beta)
    absolute=weighted_exposure(case,beta,True)
    exposure=np.r_[0.,np.cumsum(positive)]
    def hazard(_,value):
        d=-math.expm1(-value[0])
        return [a/(d+d0)+b*d*d]
    # D depends on cumulative weighted dose alone for this candidate law.
    # Integrate its autonomous ODE adaptively instead of accepting an RK
    # error at the steep, near-fresh passivation boundary as fitted physics.
    if exposure[-1]>0:
        sol=solve_ivp(hazard,(0.,exposure[-1]),[0.],method='DOP853',dense_output=True,
                      rtol=1e-9/subdivisions,atol=1e-12/subdivisions)
        if not sol.success:raise ValueError('Irreversible dose integration failed')
        h=sol.sol(exposure)[0]
    else:h=np.zeros_like(exposure)
    dt=np.diff(case['edges'])
    if np.any(dt<=0):raise ValueError('Forward physical time required')
    if reversible:
        # Existing damage increases susceptibility; no second damage state.
        fractions=(np.arange(subdivisions)+.5)/subdivisions
        hm=h[:-1,None]+np.diff(h)[:,None]*fractions
        susceptibility=-np.expm1(-hm)
        rates=(kappa*absolute/dt)[:,None]*susceptibility
        x=access_history(0.,rates.ravel(),1/tau,np.repeat(dt/subdivisions,subdivisions))[::subdivisions]
    else:x=np.zeros_like(h)
    positions=case['positions']
    available=np.exp(-h)*(1-x)
    # One measured C0 fixes scale only; both states retain their prehistory.
    prediction=available[positions]/available[positions[0]]
    return dict(prediction=prediction,damage=-np.expm1(-h),blocked=x,
                available=available,healthy=np.exp(-h),reference_damage=-np.expm1(-h[positions]),
                reference_blocked=x[positions],absolute_weighted_dose=float(absolute.sum()))


def recovery_intervals(case):
    """Select long low-throughput intervals from INPUTS, not capacity gains."""
    q=np.r_[0.,np.cumsum(case['dose'].sum(axis=1))][case['positions']]*1000
    dt=np.diff(case['days'])
    return np.flatnonzero((dt>7.)&(np.diff(q)/dt<.5))


def fit(train,seed,reversible,prefix,progress=None,simulator=simulate,kappa_upper=100.,max_nfev=220,extra_residual=None,parameter_bounds=None):
    calls=0
    def residual(p):
        nonlocal calls
        calls+=1;pieces=[]
        for c in train:
            stop=int(.75*len(c['days'])) if prefix else len(c['days'])
            y=c['capacity']/c['capacity'][0]
            simulation=simulator(p,c,reversible)
            predicted=simulation['prediction']
            pieces.extend((predicted[1:stop]-y[1:stop])/math.sqrt(stop-1))
            ids=recovery_intervals(c);ids=ids[ids+1<stop]
            # Explicit engineering objective: long-rest recovery receives one
            # component alongside whole-history RMS. Not independent targets
            # or a statistical likelihood: both come from the same references.
            if len(ids):pieces.extend(((predicted[ids+1]-predicted[ids])-(y[ids+1]-y[ids]))/math.sqrt(len(ids)))
            if extra_residual is not None:pieces.extend(extra_residual(c,simulation,stop))
            availability=simulation['available'][c['positions'][0]]
            implied_stock=c['capacity'][0]/availability
            # Explicit stock bound. Final acceptance below is a hard gate;
            # this residual only guides the optimizer away from violations.
            pieces.append(100.*max(implied_stock/3.25-1.,0.))
        if progress and calls%100==0:progress(calls,float(np.linalg.norm(pieces)))
        return pieces
    lower=[-16.,-16.,math.log(.0001),0.]
    upper=[3.,8.,math.log(.2),15.]
    if reversible:
        # Separates days-scale recovery from the existing 3/100-second RCs.
        lower.extend([math.log(1e-6),math.log(.5)])
        upper.extend([math.log(kappa_upper),math.log(100.)])
    if parameter_bounds is not None:
        lower,upper=parameter_bounds
    seed=np.clip(seed,np.asarray(lower)+1e-8,np.asarray(upper)-1e-8)
    result=least_squares(residual,seed,bounds=(lower,upper),max_nfev=max_nfev,ftol=2e-7,xtol=2e-7,gtol=2e-7)
    if not result.success:raise ValueError('Fit did not converge: '+result.message)
    return result.x,dict(cost=float(result.cost),evaluations=result.nfev,message=result.message)


def run(output,input_cache=None,seed_run=None):
    output.mkdir(parents=True,exist_ok=False)
    previous=json.loads((PREVIOUS/'frozen-candidate.json').read_text())
    electrical_path=Path('examples/battery-models/panasonic-ncr18650b-fresh-electrical-v1.json')
    electrical=json.loads(electrical_path.read_text())['parameters']
    plan=dict(fit_cells=['2_117','2_079'],development_cells=['2_118','2_081'],
        roles='Same explicit roles as state-rate-r2.079 was previously viewed development;081 fit previous law. No independent-final claim.',
        retained_seed=str(PREVIOUS/'frozen-candidate.json'),retained_seed_sha256=digest(PREVIOUS/'frozen-candidate.json'),
        law='Ddot=(1-D)*(a/(D+d0)+b*D^2)*dQplus_weighted/dt; Xdot=kappa*D*(dQabs_weighted/dt)*(1-X)-X/tau',
        exposure='Qweighted=sum(dAh/(3.25Ah*1000)*exp(beta*(V-3.7)))',
        voltage_quadrature='Second-order central moments inside voltage bins when present; no empirical correction coefficient',
        observation='C/C0=(1-D)*(1-X)/((1-Dinitial_reference)*(1-Xinitial_reference))',
        state_start='D=X=0 at first logged raw test; propagate all logged prehistory before C0. Earlier usage unknown.',
        stock_constraint='Implied initial total capacity=C0/initial_available_fraction must not exceed nominal3.25Ah (acceptance tolerance1e-6Ah).',
        input_cache=str(input_cache) if input_cache else None,
        seed_run=str(seed_run) if seed_run else None,
        seed_run_sha256=digest(seed_run/'frozen-candidates.json') if seed_run else None,
        gaps='Unlogged inter-test gaps treated as no external current; no source time shifting. Rounded test overlaps preserved as independent increments.',
        selection='Fit first75% of reference points plus input-selected low-throughput recovery contrasts; last25% select family; complete fit on same two cells only',
        recovery_objective='One contrast RMS component per training cell; intervals>7days with positive nominal charges/day<0.5, selected without capacity targets. Correlated with capacity curve, not likelihood.',
        native_installed=False,final_cells_opened=False,
        rc_audit=dict(profile=str(electrical_path),sha256=digest(electrical_path),
                      taus_s=[b['tau_s'] for b in electrical['rc_branches']],
                      memory_after_one_day_max=math.exp(-86400/max(b['tau_s'] for b in electrical['rc_branches'])),
                      conclusion='Existing frozen RC cannot retain initial polarization across15days. Does NOT exclude resistance/cutoff or temperature changes in capacity.'))
    save(output/'plan.json',plan)
    for name in ('reversible_aging_pair.py','reversible_access.py','state_aging_pair.py'):
        (output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    cases=[]
    for protocol,cell,role in CELLS:
        if input_cache:
            import shutil
            c=load_case(input_cache,cell)
            if not c['history_prefix_included'] or not c['absolute_charge_included'] or digest(Path(c['raw']))!=c['raw_sha256']:
                raise ValueError('Incompatible or changed input cache')
            for suffix in ('json','npz'):shutil.copyfile(input_cache/(cell+'-input.'+suffix),output/(cell+'-input.'+suffix))
            cases.append(load_case(output,cell))
        else:cases.append(extract(protocol,cell,role,output,bin_days=.25,include_prefix=True,include_discharge=True))
        print('input',cell,flush=True)
    save(output/'input-manifest.json',dict(cases=[dict(id=c['id'],raw=c['raw'],raw_sha256=c['raw_sha256'],
        input_sha256=digest(output/(c['id']+'-input.npz')),metadata_sha256=digest(output/(c['id']+'-input.json')),
        voltage_moments=c.get('voltage_moments',False)) for c in cases]))
    train=cases[:2];initial=previous['parameters'][:4]
    status=dict(kind='calendar_capacity',model='panasonic-ncr18650b',run=output.name,status='running',
                stage='Irreversible damage + slow reversible accessibility',cases=[],
                holdout='117/079 fit;118/081 excluded from fit. Prior RC unchanged; no final files opened.')
    save(output/'status.json',status)
    selection=[]
    for reversible in (False,True):
        label='reversible' if reversible else 'irreversible'
        seeds=[initial] if not reversible else [[*initial,math.log(.05),math.log(t)] for t in (3.,30.)]
        seed_folder=seed_run or input_cache
        if seed_folder and (seed_folder/'frozen-candidates.json').exists():
            prior=json.loads((seed_folder/'frozen-candidates.json').read_text())['families'][label]['parameters']
            seeds.insert(0,prior)
        attempts=[]
        for seed in seeds:
            def progress(calls,error):
                print('fit',label,calls,error,flush=True)
            p,info=fit(train,seed,reversible,True,progress)
            attempts.append((info['cost'],p,info))
        _,p,info=min(attempts,key=lambda x:x[0])
        errors=[]
        for c in train:
            stop=int(.75*len(c['days']));y=c['capacity']/c['capacity'][0]
            errors.append(float(np.mean((simulate(p,c,reversible)['prediction'][stop:]-y[stop:])**2)))
        selection.append(dict(family=label,parameters=p.tolist(),forecast_rmse_pp=float(math.sqrt(np.mean(errors))*100),optimizer=info,
                              attempts=[dict(cost=a[0],parameters=a[1].tolist(),optimizer=a[2]) for a in attempts]))
        print('selection',label,selection[-1]['forecast_rmse_pp'],p,flush=True)
    chosen=min(selection,key=lambda x:x['forecast_rmse_pp'])['family']
    save(output/'selection.json',dict(chosen=chosen,families=selection))
    # Both full fits are preserved; selection is fixed before other-cell checks.
    frozen={}
    for row in selection:
        reversible=row['family']=='reversible'
        p,info=fit(train,row['parameters'],reversible,False)
        frozen[row['family']]=dict(parameters=p.tolist(),optimizer=info,selected=row['family']==chosen,
            coefficients=dict(a=float(np.exp(p[0])),b=float(np.exp(p[1])),d0=float(np.exp(p[2])),beta=float(p[3]),
                              kappa=float(np.exp(p[4])) if reversible else 0.,tau_days=float(np.exp(p[5])) if reversible else None))
    save(output/'frozen-candidates.json',dict(model_id='panasonic-ncr18650b',families=frozen,plan=plan,
        qualification='conditional offline candidates',native_installed=False))
    reports=[];curves=[];states={}
    for c in cases:
        for label,f in frozen.items():
            out=simulate(f['parameters'],c,label=='reversible');v=out['prediction']*c['capacity'][0]
            fine=simulate(f['parameters'],c,label=='reversible',4)['prediction']*c['capacity'][0]
            e=(v-c['capacity'])/c['capacity'][0]
            intervals=recovery_intervals(c)
            mass=out['damage']+out['healthy']*out['blocked']+out['available']
            report=dict(id=c['id'],protocol=c['protocol'],split=c['split'],family=label,
                rmse_pp=float(np.sqrt(np.mean(e*e))*100),max_abs_pp=float(max(abs(e))*100),
                final_measured_ah=float(c['capacity'][-1]),final_predicted_ah=float(v[-1]),
                recovery_intervals=[dict(start_day=float(c['days'][i]),end_day=float(c['days'][i+1]),observed_ah=float(c['capacity'][i+1]-c['capacity'][i]),predicted_ah=float(v[i+1]-v[i])) for i in intervals],
                damage_monotone=bool(np.all(np.diff(out['damage'])>=0)),
                partition_max_residual=float(max(abs(mass-1))),
                step_refinement_max_ah=float(max(abs(v-fine))),
                reference_initial_blocked=float(out['reference_blocked'][0]))
            report['implied_initial_capacity_ah']=float(c['capacity'][0]/out['available'][c['positions'][0]])
            report['stock_bound_passed']=report['implied_initial_capacity_ah']<=3.250001
            reports.append(report)
            curves.append(dict(id=c['id']+'/'+c['protocol']+'/'+label,split=c['split'],days=c['days'].tolist(),
                measured_capacity_ah=c['capacity'].tolist(),predicted_capacity_ah=v.tolist(),rmse_fraction=report['rmse_pp']/100))
            states[c['id']+'/'+label]=dict(days=c['edges'].tolist(),damage=out['damage'].tolist(),blocked=out['blocked'].tolist(),available=out['available'].tolist())
            print('result',report,flush=True)
    save(output/'states.json',states)
    save(output/'report.json',dict(chosen=chosen,cases=reports,frozen_sha256=digest(output/'frozen-candidates.json')))
    status.update(status='comparison complete; candidates not native qualified',cases=curves)
    save(output/'status.json',status)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for ax,c in zip(axes.flat,cases):
        ax.plot(c['days'],c['capacity'],'o',ms=3,label='Measured')
        for curve in curves:
            if curve['id'].startswith(c['id']+'/'):
                ax.plot(curve['days'],curve['predicted_capacity_ah'],label=curve['id'].split('/')[-1])
        ax.set(title=c['id']+'/'+c['protocol']+' '+c['split'],xlabel='Physical days',ylabel='Capacity, Ah');ax.grid(alpha=.25);ax.legend()
    fig.tight_layout();fig.savefig(output/'comparison.png',dpi=150);plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path);parser.add_argument('--input-cache',type=Path);parser.add_argument('--seed-run',type=Path)
    args=parser.parse_args();run(args.output,args.input_cache,args.seed_run)
