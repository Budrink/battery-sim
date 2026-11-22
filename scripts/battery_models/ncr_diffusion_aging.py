"""Fit inherited maturation states to electrical Q/transport, then cutoff.

This two-stage screen uses first-repeat electrical parameter estimates as
uncertain observations. No second-repeat capacity enters the optimizer. Full
history states start at the original first logged sample; no age/time shift.
"""
import argparse
import json
from pathlib import Path
import shutil
import time
from collections import OrderedDict

import numpy as np
from scipy.optimize import least_squares

from .maturation import Simulator, BOUNDS
from .repeat_access_data import load
from .ncr_diffusion_data import load as electrical_data
from .charge_diffusion import initial_occupancy, cutoff, cutoff_batch
from .sources import save,digest
from .diffusion_aging_observation import parameters as observation_parameters


def temperature_coordinate(case, first=True):
    key='first_temperature_c' if first else 'second_temperature_c'
    kelvin=np.array([r[key]+273.15 for r in case['repeat_rows']])
    if np.any(kelvin<=0) or not np.isfinite(kelvin).all():raise ValueError('Invalid measured temperature')
    return 298.15/kelvin-1.


def training_prefix(case, count):
    """Causal input prefix through the last included first-repeat endpoint."""
    stop=int(case['first_positions'][count-1])
    result=case.copy()
    result['edges']=case['edges'][:stop+1]
    for key in ('dose','absolute_dose','positive_m1','positive_m2','absolute_m1','absolute_m2'):
        if key in case:result[key]=case[key][:stop]
    keep=case['positions']<=stop
    for key in ('positions','days','capacity','baseline'):
        if key in case:result[key]=case[key][keep]
    result['first_positions']=case['first_positions'][:count]
    result['first_capacity']=case['first_capacity'][:count]
    result['repeat_rows']=case['repeat_rows'][:count]
    return result


def run(output,electrical,seed_run=None,feedback_cap=None,initial_transport=False,include_081=False,cutoff_fit=False,damage_power=False,thermal_transport=False,shape_fit=False,thermal_additive=False,inputs=Path('data/development/ncr-repeat-access-inputs-20261120-r1'),capacity_scale=.05,shared_damage_transport=False):
    started=time.monotonic()
    if not np.isfinite(capacity_scale) or capacity_scale<=0:raise ValueError('Positive finite capacity residual scale required')
    if damage_power and not initial_transport:raise ValueError('Power family requires explicit initial transport scope')
    if thermal_transport and not initial_transport:raise ValueError('Thermal screen requires explicit initial characterization')
    if shape_fit and not cutoff_fit:raise ValueError('Shape residual requires the direct cutoff observation')
    if thermal_additive and not thermal_transport:raise ValueError('Additive thermal branch requires thermal transport')
    if shared_damage_transport and not thermal_additive:raise ValueError('Shared damage transport requires additive thermal branch')
    output.mkdir(parents=True,exist_ok=False)
    seed_path=Path('data/calibration/model-ncr-maturation-20261120-r5/frozen-candidate.json')
    old=json.loads(seed_path.read_text()); common=json.loads((electrical/'frozen-common.json').read_text())
    targets=json.loads((electrical/'conditional-parameters.json').read_text())
    fit_cells=('2_117','2_079','2_081') if include_081 else ('2_117','2_079')
    check_cells=[c for c in ('2_118','2_081') if c not in fit_cells]
    save(output/'plan.json',dict(seed=str(seed_path),seed_sha256=digest(seed_path),
        electrical_source=str(electrical),electrical_sha256=digest(electrical/'frozen-common.json'),
        conditional_targets_sha256=digest(electrical/'conditional-parameters.json'),
        input_source=str(inputs),input_manifest_sha256=digest(inputs/'manifest.json'),fit=list(fit_cells),checks=check_cells,final_opened=False,
        split_change='081 is originally a fit cell in publisher split; previously held out locally, now included explicitly' if include_081 else None,
        forecast_scope='Temporal development forecast, not pristine validation: inherited parameter seeds have seen later fit-cell observations',
        law='Inherited maturation recovery n2/load-surviving; generation feedback b*D^'+('fitted_power' if damage_power else '2')+'. Q=Q0*(1-P); tau=tau0*exp(kP*P+kL*L); R0=R00*exp(kR*(P+L))',
        observation='Fit first-repeat conditional Q/tau/R estimates with engineering scales. Then predict second-repeat capacity by voltage cutoff.',
        uncertainty='Two-stage conditional parameter estimates are not direct physical measurements or a unique microscopic identification.',
        scale_Q_ah=.1,scale_log_tau=.3,scale_log_R=.2,working_capacity_tolerance_ah=.1,
        cutoff_fit=cutoff_fit,first_capacity_residual_scale_ah=capacity_scale if cutoff_fit else None,
        generation_power_fit=damage_power,generation_power_scope='Replace b*D^2 by b*D^n, 1<=n<=8; no clock, cell ID or measured later capacity in generation',
        thermal_transport=thermal_transport,thermal_scope='Conditional median measured temperature channel per discharge; sensor location unconfirmed. Arrhenius tau/R; initial tau/R normalized to common inverse-temperature reference. Not a dynamic thermal replay.',
        shape_fit=shape_fit,first_capacity_difference_scale_ah=.03 if shape_fit else None,
        shape_scope='Consecutive first-repeat capacity differences, correlated engineering residuals; not extra independent measurements',
        thermal_additive=thermal_additive,thermal_additive_scope='If enabled, fresh thermal transport plus nonnegative damage excess: factor=exp(theta*x)+expm1(state_log_factor). Effective narrow-temperature-range hypothesis, not identified microscopic components.',
        shared_damage_transport=shared_damage_transport,
        shared_damage_scope='Fresh cell transport affects only fresh term; common additive age excess is independent of initial tau/R. No extra fitted parameters.',
        initial_boundary='Same measured pre-discharge rest voltage; conditional electrical observation, not full continuous cycle voltage simulation',
        native_installed=False,seed_run=str(seed_run),seed_run_sha256=digest(seed_run/'frozen-candidate.json') if seed_run else None,
        feedback_cap=feedback_cap,initial_transport=initial_transport,
        initial_transport_scope='If enabled: first-repeat initial tau/R characterize each cell, no later check-cell targets. Exposure multiplier=(tau_initial/tau_ref)^alpha; same calibrated alpha for all cells. Conditional prognosis, not blind cell transfer.'))
    for name in ('ncr_diffusion_aging.py','maturation.py','maturation_kernel.cpp','charge_diffusion.py','diffusion_aging_observation.py'):
        shutil.copyfile(Path(__file__).with_name(name),output/name)
    simulator=Simulator(output/'kernel',recovery_power=2.,load_per_surviving=True)
    cases={cell:load(inputs,cell) for cell in fit_cells}
    for c in cases.values():
        if digest(Path(c['raw']))!=c['raw_sha256']:raise ValueError('Raw changed')
    prefix_cases={cell:training_prefix(c,int(.75*len(targets[cell]))) for cell,c in cases.items()}
    # Seed physical generation/recovery from prior work. New observation
    # coefficients do not reinterpret the previous fitted accessibility as Q.
    start=np.r_[old['parameters'],3.25,np.log(common['tau_s']),np.log(common['r0_ohm']),3.,3.,1.]
    lower=np.r_[BOUNDS[0],3.05,np.log(1.),np.log(.005),0.,0.,0.]
    upper=np.r_[BOUNDS[1],3.25,np.log(300.),np.log(.3),20.,20.,10.]
    if seed_run:start=np.array(json.loads((seed_run/'frozen-candidate.json').read_text())['parameters'])
    tau_ref=float(np.exp(np.mean([targets[c][0]['parameters'][1] for c in ('2_117','2_079')])))
    r_ref=float(np.exp(np.mean([targets[c][0]['parameters'][2] for c in ('2_117','2_079')])))
    thermal_ref=float(np.mean([temperature_coordinate(cases[c])[0] for c in ('2_117','2_079')]))
    if initial_transport:
        if len(start)==12:start=np.r_[start,1.]
        lower=np.r_[lower,0.];upper=np.r_[upper,6.]
        original_exposure=simulator.exposure
        simulator.transport_power=1.
        simulator.exposure=lambda case,beta:original_exposure(case,beta)*(case['initial_tau_s']/tau_ref)**simulator.transport_power
    if thermal_transport:
        if len(start)==13:start=np.r_[start,5.,2.]
        lower=np.r_[lower,0.,0.];upper=np.r_[upper,60.,30.]
    damage_index=15 if thermal_transport else 13
    if damage_power:
        if len(start)==damage_index:start=np.r_[start,2.]
        lower=np.r_[lower,1.];upper=np.r_[upper,8.]
    if len(start)!=len(lower):raise ValueError('Seed parameter layout does not match the requested family')
    if feedback_cap is not None:upper[1]=np.log(feedback_cap)
    start=np.clip(start,lower+1e-9,upper-1e-9)
    status=dict(kind='calendar_capacity',model='panasonic-ncr18650b',run=output.name,status='running',
        stage='Maturation fit to charge stock, diffusion time and resistance',cases=[],holdout='Excluded: '+','.join(check_cells)+'; final cells sealed')
    save(output/'status.json',status)
    live=Path('data/calibration/model-electrical-live/status.json');tmp=live.with_suffix('.new')
    tmp.unlink(missing_ok=True);tmp.symlink_to((output/'status.json').resolve());tmp.replace(live)
    calls=0;last_progress=started-20.
    first_rows={cell:[r for r in electrical_data(cell) if r['repeat']==0] for cell in cases} if cutoff_fit else {}
    first_inputs={cell:(np.array([r['current_a'] for r in rows]),
        np.array([initial_occupancy(r['initial_v'],common['ocv_parameters']) for r in rows]),
        np.array([r['capacity_ah'] for r in rows])) for cell,rows in first_rows.items()}
    state_endpoints=OrderedDict()
    def first_capacities(cell,par):
        current,z,_=first_inputs[cell]
        return cutoff_batch(current[:len(par)],z[:len(par)],par[:,0],common['surface_fraction'],np.exp(par[:,1]),
            np.exp(par[:,2]),common['fast_r_ohm'],common['ocv_parameters'])['capacity_ah']
    def parameters(p,c,positions,first=True):
        if damage_power:simulator.generation_power=float(p[damage_index])
        initial_delta=temperature_coordinate(c)[0]-thermal_ref if thermal_transport else 0.
        if initial_transport:
            c['initial_tau_s']=float(np.exp(targets[c['id']][0]['parameters'][1]-(p[13]*initial_delta if thermal_transport else 0.)));simulator.transport_power=float(p[12])
        # Observation-only finite differences do not change the ODE. Cache
        # exact endpoint states keyed by all physical forcing parameters,
        # never approximate neighbouring parameter values or trajectories.
        state_key=(id(c),positions.tobytes(),tuple(p[:6]),
            float(p[12]) if initial_transport else None,
            c.get('initial_tau_s'),float(simulator.generation_power))
        if state_key not in state_endpoints:
            s=simulator(p[:6],c)
            state_endpoints[state_key]=(s['persistent'][positions],s['labile'][positions])
            if len(state_endpoints)>64:state_endpoints.popitem(last=False)
        pp,ll=state_endpoints[state_key]
        key='first_temperature_c' if first else 'second_temperature_c'
        return observation_parameters(p,pp,ll,
            initial_tau_s=np.exp(targets[c['id']][0]['parameters'][1]),
            initial_r_ohm=np.exp(targets[c['id']][0]['parameters'][2]),
            tau_reference_s=tau_ref,r_reference_ohm=r_ref,
            temperature_c=[r[key] for r in c['repeat_rows']],initial_temperature_c=c['repeat_rows'][0]['first_temperature_c'],
            thermal_reference_coordinate=thermal_ref,initial_transport=initial_transport,
            thermal_transport=thermal_transport,thermal_additive=thermal_additive,shared_damage_transport=shared_damage_transport)
    def objective(p,prefix):
        nonlocal calls,last_progress
        pieces=[];previews=[]
        for cell,c in cases.items():
            measured=np.array([v['parameters'][:3] for v in targets[cell]])
            count=int(.75*len(measured)) if prefix else len(measured)
            if prefix:c=prefix_cases[cell]
            estimated=parameters(p,c,c['first_positions'])
            pieces.extend(((estimated[:count]-measured[:count])/[.1,.3,.2]/np.sqrt(count)).ravel())
            if cutoff_fit:
                cap=first_capacities(cell,estimated);actual=first_inputs[cell][2]
                pieces.extend((cap[:count]-actual[:count])/capacity_scale/np.sqrt(count))
                if shape_fit:pieces.extend(np.diff(cap[:count]-actual[:count])/.03/np.sqrt(count-1))
                previews.append(dict(id=cell+'/first-repeat-fit-preview',split='training prefix' if prefix else 'training',
                    days=c['edges'][c['first_positions']][:count].tolist(),measured_capacity_ah=actual[:count].tolist(),
                    predicted_capacity_ah=cap[:count].tolist(),rmse_fraction=float(np.sqrt(np.mean((cap[:count]-actual[:count])**2))/actual[0])))
        calls+=1
        if calls%100==0 or time.monotonic()-last_progress>=20.:
            last_progress=time.monotonic()
            status['stage']=f'Electrical aging {"prefix" if prefix else "full"}, calls{calls}, residual{np.linalg.norm(pieces):.4g}'
            if cutoff_fit:status['cases']=previews
            status.update(evaluations=calls,wall_s=time.monotonic()-started)
            save(output/'checkpoint.json',dict(parameters=p.tolist(),prefix=prefix,evaluations=calls,
                scope='Latest objective evaluation, possibly finite-difference perturbation; not a converged candidate'))
            save(output/'status.json',status);print(status['stage'],flush=True)
        return pieces
    attempts=[]
    for prefix in (True,False):
        status.update(start=1 if prefix else 2,starts=2)
        result=least_squares(lambda p:objective(p,prefix),start,bounds=(lower,upper),max_nfev=350,x_scale='jac',ftol=1e-5,xtol=1e-8,gtol=1e-8)
        row=dict(prefix=prefix,parameters=result.x.tolist(),cost=float(result.cost),success=bool(result.success),nfev=result.nfev)
        attempts.append(row);save(output/'attempts.json',attempts)
        if not result.success:raise ValueError('Aging optimization did not converge; prefix preserved')
        start=result.x
        if prefix:
            forecast=[]
            for cell,c in cases.items():
                observed=np.array([v['parameters'][:3] for v in targets[cell]])
                count=int(.75*len(observed));estimated=parameters(start,c,c['first_positions'])
                error=estimated[count:]-observed[count:]
                forecast.append(dict(cell=cell,Q_rmse_ah=float(np.sqrt(np.mean(error[:,0]**2))),
                    log_tau_rmse=float(np.sqrt(np.mean(error[:,1]**2))),log_R_rmse=float(np.sqrt(np.mean(error[:,2]**2))),
                    scaled_rms=float(np.sqrt(np.mean((error/[.1,.3,.2])**2)))))
                if cutoff_fit:
                    ce=first_capacities(cell,estimated)[count:]-first_inputs[cell][2][count:]
                    forecast[-1].update(first_capacity_rmse_ah=float(np.sqrt(np.mean(ce**2))),first_capacity_max_abs_ah=float(np.max(abs(ce))))
            forecast_score=float(np.sqrt(np.mean([r['scaled_rms']**2 for r in forecast])))
            save(output/'forecast.json',dict(cases=forecast,score=forecast_score))
    save(output/'frozen-candidate.json',dict(parameters=start.tolist(),common=common,qualification='research candidate',native_installed=False,
        initial_transport=initial_transport,tau_reference_s=tau_ref,r_reference_ohm=r_ref,
        generation_power=float(start[damage_index]) if damage_power else 2.,fit_cells=list(fit_cells),check_cells=check_cells,cutoff_fit=cutoff_fit,shape_fit=shape_fit,shared_damage_transport=shared_damage_transport))
    if thermal_transport:
        path=output/'frozen-candidate.json';frozen=json.loads(path.read_text())
        frozen.update(thermal_transport=True,thermal_reference_coordinate=thermal_ref,
            thermal_additive=thermal_additive,
            activation_energy_tau_j_mol=float(start[13]*8.314462618*298.15),activation_energy_R_j_mol=float(start[14]*8.314462618*298.15))
        save(path,frozen)
    reports=[];curves=[]
    for cell in ('2_117','2_079','2_118','2_081'):
        c=cases.get(cell)
        if c is None:c=load(inputs,cell)
        if digest(Path(c['raw']))!=c['raw_sha256']:raise ValueError('Raw changed')
        par=parameters(start,c,c['positions'],first=False)
        rows=[r for r in electrical_data(cell) if r['repeat']==1]
        predictions=[];events=[]
        for r,(q,lt,lr) in zip(rows,par):
            z=initial_occupancy(r['initial_v'],common['ocv_parameters'])
            event=cutoff(r['current_a'],z,q,common['surface_fraction'],np.exp(lt),np.exp(lr),common['fast_r_ohm'],common['ocv_parameters'])
            events.append(event);predictions.append(event['capacity_ah'])
        measured=np.array([r['capacity_ah'] for r in rows]);prediction=np.array(predictions);e=prediction-measured
        valid=all(r['event']=='voltage_cutoff' for r in events)
        report=dict(cell=cell,role='fit_cell_withheld_repeat' if cell in cases else 'development_cell',
            capacity_rmse_ah=float(np.sqrt(np.mean(e*e))),capacity_rmse_pp=float(100*np.sqrt(np.mean(e*e))/measured[0]),
            capacity_max_abs_ah=float(np.max(abs(e))),capacity_over_tolerance_count=int(np.count_nonzero(abs(e)>.1)),
            final_predicted_ah=float(prediction[-1]),final_measured_ah=float(measured[-1]),
            all_voltage_cutoffs=valid,parameters=par.tolist(),events=events)
        report['capacity_difference_rmse_ah']=float(np.sqrt(np.mean(np.diff(e)**2)))
        significant=abs(np.diff(measured))>=.03
        report['shape_change_threshold_ah']=.03
        report['significant_changes']=int(significant.sum())
        report['missed_change_directions']=int(np.count_nonzero(significant & (np.diff(measured)*np.diff(prediction)<=0)))
        reports.append(report);print('result',json.dumps({k:v for k,v in report.items() if k not in ('events','parameters')}),flush=True)
        curves.append(dict(id=cell+'/coupled-electrical-aging',split=report['role'],days=c['days'].tolist(),
            measured_capacity_ah=measured.tolist(),predicted_capacity_ah=prediction.tolist(),rmse_fraction=report['capacity_rmse_pp']/100))
        if cell not in cases:del c
    save(output/'report.json',reports)
    within=all(r['capacity_max_abs_ah']<=.1 and r['all_voltage_cutoffs'] for r in reports)
    save(output/'acceptance.json',dict(working_tolerance_ah=.1,all_points_within_tolerance=within,
        scope='Conditional electrical boundaries; not a continuous lifetime voltage/energy validation',final_opened=False))
    status.update(status='complete; conditional tolerance passed' if within else 'complete; experimental transfer FAILED',
        stage='Full input-history aging plus conditional voltage-cutoff observation; 0.1 Ah pointwise tolerance',cases=curves,
        evaluations=calls,wall_s=time.monotonic()-started)
    save(output/'status.json',status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--electrical',type=Path,required=True)
    p.add_argument('--seed-run',type=Path);p.add_argument('--feedback-cap',type=float)
    p.add_argument('--initial-transport',action='store_true')
    p.add_argument('--include-081',action='store_true',help='Explicitly include exposed 081 in fit; retain118 and sealed final cells')
    p.add_argument('--cutoff-fit',action='store_true',help='Include first-repeat capacity-to-cutoff residual; second repeats remain withheld')
    p.add_argument('--damage-power',action='store_true',help='Fit the common power of accumulated damage in positive feedback')
    p.add_argument('--thermal-transport',action='store_true',help='Use measured temperature channel (sensor location unconfirmed) for conditional Arrhenius transport and resistance')
    p.add_argument('--shape-fit',action='store_true',help='Also constrain consecutive first-repeat capacity changes')
    p.add_argument('--thermal-additive',action='store_true',help='Separate fresh thermal response and positive damage-related transport excess')
    p.add_argument('--inputs',type=Path,default=Path('data/development/ncr-repeat-access-inputs-20261120-r1'))
    p.add_argument('--capacity-scale',type=float,default=.05,help='Engineering residual scale for directly measured first-repeat capacity, Ah')
    p.add_argument('--shared-damage-transport',action='store_true',help='Common age transport excess independent of each cell initial tau/R')
    a=p.parse_args()
    try:run(a.output,a.electrical,a.seed_run,a.feedback_cap,a.initial_transport,a.include_081,a.cutoff_fit,a.damage_power,a.thermal_transport,a.shape_fit,a.thermal_additive,a.inputs,a.capacity_scale,a.shared_damage_transport)
    except Exception as error:
        path=a.output/'status.json'
        if path.exists():s=json.loads(path.read_text());s.update(status='failed; prefix preserved',stage=str(error));save(path,s)
        raise
