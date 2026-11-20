"""Cross-source HG2 RC heat replay on KIT's measured oil-bath windows.

Frozen electrical, entropy, steel/core and fixture parameters. This is a
conditional source transfer check, with observed SOC and coarse source current;
no final validation or microscopic aging promotion is implied.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scripts.hg2.thermal_source import load_windows
from scripts.hg2.thermal_network import ThermalNetwork
from scripts.hg2.thermal_status import publish
from .heat_bridge import dissipative_heat,replay_interval_energy
from .characterization import evaluate
from .sources import save,digest
from .hg2_feedback import dissipative_feedback
from .hg2_joint import charge_audit


def run(output, electric_path=Path('data/calibration/model-electrical-hg2-20261119-r4/frozen-candidate.json'), temperature_feedback=False, closed_soc=False):
    output.mkdir(parents=True,exist_ok=False)
    thermal_path=Path('examples/calibration/hg2-kit-cycle-heat-candidate-20261119-r3.json')
    electric=json.loads(electric_path.read_text());thermal=json.loads(thermal_path.read_text())
    mesh_path=Path(thermal['qualification'])/'base-cuda.json';mesh=json.loads(mesh_path.read_text())
    cases,policy=load_windows(Path(thermal['source']))
    reports={};displayed=[]
    save(output/'source.json',dict(electrical=str(electric_path),electrical_sha256=digest(electric_path),
         thermal=str(thermal_path),thermal_sha256=digest(thermal_path),mesh_sha256=digest(mesh_path),
         source_current='30 s averaged logger samples; linear reconstruction cannot resolve unobserved I²',
         temperature_feedback=temperature_feedback,
         soc_source='Initial publisher SOC plus integrated current / preceding measured capacity; no later reset' if closed_soc else 'Publisher SOC throughout',
         code_sha256={name:digest(Path(__file__).with_name(name)) for name in ('hg2_rc_thermal.py','hg2_feedback.py','heat_bridge.py','polarization.py')},
         final_validation_opened=False,scope='Previously viewed KIT development cases; frozen cross-source RC transfer'))
    (output/'source.py').write_text(Path(__file__).read_text())
    publish(output,status='running',stage='HG2: accounted RC heat into physical steel/core',cases=[],
            assessment='Frozen cross-source check; observed SOC, measured oil bath, no final validation')
    for c in cases:
        group=str(c['bath_target_c']);model=electric['temperature_groups'][group+'degC']
        t=c['time_s'];bath=c['bath_k'];i=c['current_a']
        soc=c['soc_percent']/100;initialization=None
        if closed_soc:
            initialization,soc=charge_audit(c)
            model=dict(model,c20_discharge_capacity_ah=initialization['initial_measured_capacity_ah'])
        trace=dict(time=t,current=i,ah=model['c20_discharge_capacity_ah']*(soc-1),
                   voltage=c['voltage_v'],source_sha256=next(iter(c['inputs'].values())))
        electrical,_=evaluate(model,trace)
        heat=dissipative_heat(trace,model)
        network=ThermalNetwork(mesh,bath_scale=thermal['bath_h_w_per_m2_k'][group]/100,
                               contact_scale=thermal['contents_contact_scale'])
        entropy=np.interp(soc*100,thermal['soc_percent'],thermal['entropy_mv_per_k'])*.001
        core=bath.copy()
        for iteration in range(12):
            if temperature_feedback:
                heat=dissipative_feedback(electric,t,i,soc,core)
            reversible_power=i*core*entropy
            reversible_j=np.diff(t)*(reversible_power[:-1]+reversible_power[1:])/2
            fields,balance=replay_interval_energy(network,t,heat['heat_j']+reversible_j,bath,c['measured_k'][0])
            change=float(np.max(abs(fields['HG2']-core)));core=fields['HG2']
            if change<1e-6:break
        if change>=1e-6:raise ValueError('Entropy/core feedback failed')
        residual=float(np.max(abs(balance['residual_j'])))
        if residual>1e-5:raise ValueError('Thermal ledger failed')
        side=fields['HG2:case:+x'];bottom=fields['HG2:case:-z']
        sensor=np.where(abs(side-bottom)>3,np.maximum(side,bottom),(side+bottom)/2)
        mask=t>=3600;error=sensor-c['measured_k']
        if temperature_feedback:
            voltage_error=heat['voltage_v']-c['voltage_v']
            electrical['voltage_rmse_v']=float(np.sqrt(np.mean(voltage_error**2)))
            electrical['voltage_bias_v']=float(np.mean(voltage_error))
        reports[c['id']]=dict(original_split=c['split'],role='previously viewed development check',
            temperature_feedback=temperature_feedback,
            closed_soc=closed_soc,soc_initialization=initialization,
            soc_range=[float(soc.min()),float(soc.max())],soc_outside_table_fraction=float(np.mean((soc<0)|(soc>1))),
            core_temperature_range_c=[float(core.min()-273.15),float(core.max()-273.15)],
            warm_law_outside_support_fraction=float(np.mean((core<298.15)|(core>313.15))),
            voltage_rmse_v=electrical['voltage_rmse_v'],voltage_bias_v=electrical['voltage_bias_v'],
            conditional_soc_counter_vs_current_error_ah=electrical['counter_vs_current_max_error_ah'],
            shell_rmse_k=float(np.sqrt(np.mean(error[mask]**2))),shell_bias_k=float(np.mean(error[mask])),
            measured_rise_above_bath_k=float(np.max(c['measured_k']-bath)),
            model_rise_above_bath_k=float(np.max(sensor-bath)),
            thermal_residual_j=residual,rc_residual_j=float(np.max(abs(heat['rc']['residual_j']))),
            ohmic_heat_j=float(heat['ohmic_heat_j'].sum()),polarization_heat_j=float(heat['polarization_heat_j'].sum()),
            reversible_heat_j=float(reversible_j.sum()),entropy_feedback_iterations=iteration+1)
        np.savez_compressed(output/(c['id']+'.npz'),time_s=t,current_a=i,soc_percent=soc*100,publisher_soc_percent=c['soc_percent'],bath_k=bath,
            measured_k=c['measured_k'],core_k=core,side_k=side,bottom_k=bottom,source_heat_j=heat['heat_j']+reversible_j,
            thermal_residual_j=balance['residual_j'])
        ids=np.unique(np.r_[np.arange(0,len(t),max(1,len(t)//1800)),len(t)-1])
        displayed.append(dict(id=c['id'],description='Previously viewed KIT case; frozen McMaster RC transfer',
            time_s=t[ids].tolist(),current_a=i[ids].tolist(),bath_c=(bath[ids]-273.15).tolist(),
            core_c=(core[ids]-273.15).tolist(),shell_side_c=(side[ids]-273.15).tolist(),
            shell_bottom_c=(bottom[ids]-273.15).tolist(),predicted_c=(sensor[ids]-273.15).tolist(),
            measured_c=(c['measured_k'][ids]-273.15).tolist()))
        publish(output,status='running',stage='HG2: temperature-dependent impedance + steel/core' if temperature_feedback else 'HG2: frozen RC + entropy + physical steel/core',cases=displayed,
                assessment=f"{c['id']}: shell RMSE {reports[c['id']]['shell_rmse_k']:.3f} K; parameters unchanged")
        save(output/'report.json',reports);print(c['id'],reports[c['id']],flush=True)
    publish(output,status='cross-source diagnostic complete',stage='HG2 thermal feedback; no parameter refit' if temperature_feedback else 'HG2 accounted RC heat; no parameter refit',cases=displayed,
            assessment='Development checks only. Full electrothermal/aging/native qualification remains separate.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path)
    p.add_argument('--electrical',type=Path,default=Path('data/calibration/model-electrical-hg2-20261119-r4/frozen-candidate.json'))
    p.add_argument('--temperature-feedback',action='store_true')
    p.add_argument('--closed-soc',action='store_true')
    a=p.parse_args();run(a.output,a.electrical,a.temperature_feedback,a.closed_soc)
