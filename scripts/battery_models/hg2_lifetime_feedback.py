"""Frozen HG2 lifetime coupling checks on previously exposed KIT histories.

Capacity is forecast from accepted positive charge, never later checkups.
Only the 10 ms resistance growth multiplies R0; the slow RC state is retained.
The fixed-protocol aging law uses nominal bath temperature, as identified.
"""
import argparse
import json
from pathlib import Path
import numpy as np

from scripts.hg2.model import load_cases
from scripts.hg2.analytic_aging import predict as capacity_predict
from scripts.hg2.thermal_network import ThermalNetwork
from scripts.hg2.thermal_status import publish
from .hg2_feedback import dissipative_feedback
from .heat_bridge import replay_interval_energy
from .sources import save,digest


def positive_charge(time,current):
    """Exact positive Ah of the declared linear source current, including zeros."""
    t,i=map(np.asarray,(time,current));dt=np.diff(t)
    if t.ndim!=1 or len(t)<2 or i.shape!=t.shape or np.any(dt<=0) or not np.isfinite(i).all() or not np.isfinite(t).all():
        raise ValueError('Finite, increasing current history required')
    q=dt*(np.maximum(i[:-1],0)+np.maximum(i[1:],0))/2
    cross=i[:-1]*i[1:]<0
    q[cross]=dt[cross]*np.maximum(i[:-1][cross],i[1:][cross])**2/(2*abs(i[1:][cross]-i[:-1][cross]))
    return np.r_[0.,np.cumsum(q)/3600]


def closed_soc(time,current,capacity,initial_soc):
    """Proportional loss of charged/un-charged accessible inventory hypothesis.

    dSOC=I/Q dt; capacity loss does not by itself change fractional SOC.
    No clipping/reset. This does NOT identify lost lithium or its reaction heat.
    """
    if np.any(capacity<=0) or not np.isfinite(capacity).all():
        raise ValueError('Positive finite predicted capacity required')
    return initial_soc+np.r_[0.,np.cumsum(np.diff(time)*(current[:-1]/capacity[:-1]+current[1:]/capacity[1:])/7200)]


def run(output,cell_ids,soc_mode='publisher',chunk=10000,source=None,policy_path=None):
    output.mkdir(parents=True,exist_ok=False)
    profile_path=Path('examples/battery-models/lg-inr18650hg2-electrical-v3.json')
    selected_path=Path('examples/battery-models/lg-inr18650hg2-v1.json')
    thermal_path=Path('examples/calibration/hg2-kit-cycle-heat-candidate-20261119-r3.json')
    source=source or Path('data/calibration/hg2-thermal-lifetime-20261119-r1')
    policy_path=policy_path or Path('data/calibration/hg2-thermal-windows-20261119-r7/policy.json')
    series_path=Path('data/calibration/hg2-series-004/series.json')
    policy=json.loads(policy_path.read_text())
    if policy.get('final_validation_opened') or any('final' in c.get('split','').lower() for c in policy['cases']):
        raise ValueError('Final-validation cases require a frozen validation runner')
    for path,expected in policy.get('profiles',{}).items():
        if digest(Path(path))!=expected:raise ValueError('Predeclared component changed')
    allowed={c['id']:c for c in policy['cases']}
    if not cell_ids or any(c not in allowed for c in cell_ids):
        raise ValueError('Only previously exposed thermal development cells allowed')
    electrical=json.loads(profile_path.read_text())['parameters'];selected=json.loads(selected_path.read_text())
    thermal=json.loads(thermal_path.read_text());_,cases=load_cases(series_path)
    cases={c['id']:c for c in cases if c['id'] in cell_ids}
    capacity_model=selected['aging']['warm_cycling']['coefficients']
    resistance=selected['aging']['resistance']['coefficients']['models']['10ms']
    mesh=json.loads((Path(thermal['qualification'])/'base-cuda.json').read_text())
    save(output/'source.json',dict(profiles={str(p):digest(p) for p in (profile_path,selected_path,thermal_path,policy_path,series_path)},
        soc_mode=soc_mode,cells=cell_ids,final_validation_opened=False,parameters_refitted=False,
        capacity='C0 * retained warm law(positive measured-current Ah / original 3 Ah); no future capacity feedback',
        resistance='R0 * exp(a*D+b*D²), D=1-Cpred/C0; RC unchanged; SOC-uniform aging multiplier is a testable hypothesis',
        aging_temperature='Nominal bath as identified; core temperature not substituted; calendar not added',
        limits='Development only; publisher SOC conditioning or disclosed unclipped charge-integrated SOC; aging is empirical accessible capacity, not microscopic chemistry'))
    (output/'source.py').write_text(Path(__file__).read_text())
    reports={};displayed=[]
    publish(output,status='running',stage='HG2 lifetime: forecast capacity and R0 growth',cases=[],assessment='No parameter fit. Final validation remains sealed.')
    for cid in cell_ids:
        c=cases[cid];path=source/(cid+'.npz')
        expected=allowed[cid].get('prepared_input_sha256')
        if expected and digest(path)!=expected:raise ValueError('Prepared thermal input changed')
        with np.load(path) as raw:
            # Start at first measured reference capacity, preserving its exact
            # physical timestamp. No later reinitialization or counter reset.
            original_t=raw['absolute_timestamp_s'];start=c['time'][0]
            if not original_t[0]<=start<original_t[-1]:raise ValueError('Initial capacity boundary outside log')
            t=np.r_[start,original_t[original_t>start]]
            a={name:np.interp(t,original_t,raw[name]) for name in ('current_a','soc_percent','bath_k','measured_k','voltage_v')}
            uncertain=np.interp(t,original_t,raw['uncertain_bath'].astype(float))>0
        i=a['current_a'];q=positive_charge(t,i);n=q/3.
        retention=capacity_predict(capacity_model,c,q=n);capacity=c['initial_capacity']*retention
        damage=1-retention
        rfactor=np.exp(sum(resistance['parameters'][k-1]*damage**k for k in range(1,resistance['degree']+1)))
        integrated=closed_soc(t,i,capacity,a['soc_percent'][0]/100)
        soc=integrated if soc_mode=='integrated' else a['soc_percent']/100
        group=str(allowed[cid]['bath_target_c'])
        network=ThermalNetwork(mesh,bath_scale=thermal['bath_h_w_per_m2_k'][group]/100,contact_scale=thermal['contents_contact_scale'])
        valid_checks=(c['time']>=t[0])&(c['time']<=t[-1])
        q_at_checks=np.interp(c['time'][valid_checks],t,n)
        cap_at_checks=c['initial_capacity']*capacity_predict(capacity_model,c,q=q_at_checks)
        cap_errors=cap_at_checks-c['capacity'][valid_checks]
        report=dict(role='Previously exposed development cell',original_split=c['split'],days=float((t[-1]-t[0])/86400),
            source=str(path),source_sha256=digest(path),initial_timestamp_s=float(start),initial_soc=float(soc[0]),
                capacity_rmse_ah=float(np.sqrt(np.mean(cap_errors[1:]**2))) if len(cap_errors)>1 else None,
            capacity_checks=dict(timestamp_s=c['time'][valid_checks].tolist(),measured_ah=c['capacity'][valid_checks].tolist(),predicted_ah=cap_at_checks.tolist()),
            current_exposure_vs_checkup_counter_max_ah=float(np.max(abs((q_at_checks-c['nominal_charges'][valid_checks])*3))),
            integrated_soc_range=[float(integrated.min()),float(integrated.max())],
            integrated_soc_outside_fraction=float(np.mean((integrated<0)|(integrated>1))),
            capacity_final_ah=float(capacity[-1]),r0_factor_final=float(rfactor[-1]),runs={})
        for aged in (False,True):
            tag='forecast-aging' if aged else 'fresh-R0-control'
            key=cid+'/'+tag
            fields={name:np.empty(len(t)) for name in ('core_k','side_k','bottom_k','sensor_k','predicted_voltage_v')}
            state=np.full(len(network.capacity),a['measured_k'][0]);rc_v=0.
            ledgers=dict(thermal_max_residual_j=0.,rc_max_residual_j=0.,ohmic_heat_j=0.,polarization_heat_j=0.,reversible_heat_j=0.,boundary_out_j=0.,stored_change_j=0.)
            for begin in range(0,len(t)-1,chunk):
                end=min(len(t),begin+chunk+1);s=slice(begin,end)
                core=a['bath_k'][s].copy();entropy=np.interp(soc[s]*100,thermal['soc_percent'],thermal['entropy_mv_per_k'])*.001
                factor=rfactor[s] if aged else np.ones(end-begin)
                for iteration in range(16):
                    heat=dissipative_feedback(electrical,t[s],i[s],soc[s],core,initial_rc_v=rc_v,r0_factor=factor)
                    rev=i[s]*core*entropy;rev_j=np.diff(t[s])*(rev[:-1]+rev[1:])/2
                    predicted,balance,final_state=replay_interval_energy(network,t[s],heat['heat_j']+rev_j,a['bath_k'][s],state,return_final_state=True)
                    error=float(np.max(abs(predicted['HG2']-core)));core=predicted['HG2']
                    if error<1e-6:break
                if error>=1e-6 or np.max(core)>373.15:
                    save(output/'failure.json',dict(case=key,begin=begin,iteration_error_k=error,max_core_k=float(core.max())))
                    raise ValueError('Unconverged feedback or intact model domain exceeded')
                state=final_state;rc_v=heat['rc']['voltage_v'][-1]
                fields['core_k'][s]=core;fields['side_k'][s]=predicted['HG2:case:+x'];fields['bottom_k'][s]=predicted['HG2:case:-z']
                side=fields['side_k'][s];bottom=fields['bottom_k'][s]
                fields['sensor_k'][s]=np.where(abs(side-bottom)>3,np.maximum(side,bottom),(side+bottom)/2)
                fields['predicted_voltage_v'][s]=heat['voltage_v']
                ledgers['thermal_max_residual_j']=max(ledgers['thermal_max_residual_j'],float(np.max(abs(balance['residual_j']))))
                ledgers['rc_max_residual_j']=max(ledgers['rc_max_residual_j'],float(np.max(abs(heat['rc']['residual_j']))))
                for target,values in [('ohmic_heat_j',heat['ohmic_heat_j']),('polarization_heat_j',heat['polarization_heat_j']),('reversible_heat_j',rev_j)]:
                    ledgers[target]+=float(values.sum())
                for target in ('boundary_out_j','stored_change_j'):ledgers[target]+=float(balance[target][-1])
                if ledgers['thermal_max_residual_j']>1e-5 or ledgers['rc_max_residual_j']>1e-7:raise ValueError('Lifetime ledger failed')
                ids=np.unique(np.linspace(0,end-1,min(end,1800)).astype(int))
                curve=dict(id=key,description=f'{tag}; {soc_mode} SOC; {c["split"]}, development only',time_s=(t[ids]-t[0]).tolist(),
                    current_a=i[ids].tolist(),bath_c=(a['bath_k'][ids]-273.15).tolist(),core_c=(fields['core_k'][ids]-273.15).tolist(),
                    shell_side_c=(fields['side_k'][ids]-273.15).tolist(),shell_bottom_c=(fields['bottom_k'][ids]-273.15).tolist(),
                    predicted_c=(fields['sensor_k'][ids]-273.15).tolist(),measured_c=(a['measured_k'][ids]-273.15).tolist())
                publish(output,status='running',stage=f'HG2 lifetime: {key}, {end}/{len(t)} samples',cases=displayed+[curve],
                    assessment='Frozen parameters; whole thermal and RC state carried through chunks; final experiments sealed')
            mask=(t-t[0]>=3600)&~uncertain
            error=fields['sensor_k']-a['measured_k'];ve=fields['predicted_voltage_v']-a['voltage_v']
            report['runs'][tag]=dict(shell_rmse_k=float(np.sqrt(np.mean(error[mask]**2))),shell_bias_k=float(np.mean(error[mask])),
                shell_max_abs_k=float(np.max(abs(error[mask]))),voltage_rmse_v=float(np.sqrt(np.mean(ve[mask]**2))),
                all_rows_shell_rmse_k=float(np.sqrt(np.mean(error**2))),all_rows_shell_max_abs_k=float(np.max(abs(error))),
                source_temperature_rise_range_k=[float(np.min(a['measured_k']-a['bath_k'])),float(np.max(a['measured_k']-a['bath_k']))],
                core_max_c=float(np.max(fields['core_k'])-273.15),boundary_uncertain_fraction=float(np.mean(uncertain)),ledgers=ledgers)
            np.savez_compressed(output/(cid+'-'+tag+'.npz'),absolute_timestamp_s=t,**a,**fields,predicted_capacity_ah=capacity,
                                integrated_soc=integrated,used_soc=soc,positive_charge_ah=q,r0_factor=rfactor if aged else np.ones_like(rfactor),uncertain_bath=uncertain)
            displayed.append(curve);reports[cid]=report;save(output/'report.json',reports)
            print(key,report['runs'][tag],flush=True)
    publish(output,status='lifetime coupling diagnostic complete',stage='HG2 capacity forecast + R0 growth; paired controls',cases=displayed,
            assessment='Previously viewed development histories only; no coefficients refitted and no final validation targets opened.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path)
    p.add_argument('--cells',nargs='+',required=True);p.add_argument('--soc-mode',choices=['publisher','integrated'],default='publisher')
    p.add_argument('--chunk',type=int,default=10000)
    p.add_argument('--source',type=Path,help='Explicit prepared input directory for additional declared development conditions')
    p.add_argument('--policy',type=Path,help='Explicit prepared development-case policy; not a final-validation bypass')
    a=p.parse_args()
    if a.chunk<2:raise ValueError('Chunk must contain at least two intervals')
    if bool(a.source)!=bool(a.policy):p.error('--source and --policy must be supplied together')
    run(a.output,a.cells,a.soc_mode,a.chunk,a.source,a.policy)
