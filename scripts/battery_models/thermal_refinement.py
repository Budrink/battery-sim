"""Refine source interpolation, without claiming finer experimental sampling."""
import argparse
import json
from pathlib import Path
import numpy as np
from scripts.hg2.thermal_network import ThermalNetwork
from .heat_bridge import dissipative_heat,replay_interval_energy
from .sources import save,digest
from .hg2_feedback import dissipative_feedback


def check(case_path,output,group,electrical=None,temperature_feedback=False):
    original=dict(np.load(case_path))
    ep=electrical or Path('data/calibration/model-electrical-hg2-20261119-r4/frozen-candidate.json')
    tp=Path('examples/calibration/hg2-kit-cycle-heat-candidate-20261119-r3.json')
    profile=json.loads(ep.read_text());model=profile['temperature_groups'][group+'degC'];thermal=json.loads(tp.read_text())
    mesh=json.loads((Path(thermal['qualification'])/'base-cuda.json').read_text())
    network=ThermalNetwork(mesh,bath_scale=thermal['bath_h_w_per_m2_k'][group]/100,
                           contact_scale=thermal['contents_contact_scale'])
    results={};reference=None
    for factor in (1,2,4):
        old_t=original['time_s']
        t=np.r_[np.concatenate([np.linspace(a,b,factor,endpoint=False) for a,b in zip(old_t[:-1],old_t[1:])]),old_t[-1]]
        i=np.interp(t,old_t,original['current_a']);soc=np.interp(t,old_t,original['soc_percent'])
        bath=np.interp(t,old_t,original['bath_k'])
        heat=dissipative_heat(dict(time=t,current=i,ah=model['c20_discharge_capacity_ah']*(soc/100-1)),model)
        entropy=np.interp(soc,thermal['soc_percent'],thermal['entropy_mv_per_k'])*.001
        core=bath.copy()
        for _ in range(12):
            if temperature_feedback:heat=dissipative_feedback(profile,t,i,soc/100,core)
            rev=i*core*entropy;energy=heat['heat_j']+np.diff(t)*(rev[:-1]+rev[1:])/2
            fields,balance=replay_interval_energy(network,t,energy,bath,original['measured_k'][0])
            change=np.max(abs(fields['HG2']-core));core=fields['HG2']
            if change<1e-6:break
        if change>=1e-6:raise ValueError('Unconverged feedback')
        if reference is None:reference=fields
        results[str(factor)]=dict(interval_max_s=float(np.max(np.diff(t))),
            max_shell_change_from_original_k=max(float(np.max(abs(fields[name][::factor]-reference[name])))
              for name in fields if name!='HG2'),
            thermal_residual_j=float(np.max(abs(balance['residual_j']))),
            irreversible_heat_j=float(heat['heat_j'].sum()))
    save(output,dict(source=str(case_path),source_sha256=digest(case_path),
        code_sha256=digest(Path(__file__)),electrical_sha256=digest(ep),thermal_sha256=digest(tp),results=results,
        temperature_feedback=temperature_feedback,
        scope='Numerical refinement of assumed source interpolation only; unobserved sub-30s currents remain unknown'))
    print(json.dumps(results,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('case',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--group',choices=['25','40'],required=True)
    p.add_argument('--electrical',type=Path)
    p.add_argument('--temperature-feedback',action='store_true')
    a=p.parse_args();check(a.case,a.output,a.group,a.electrical,a.temperature_feedback)
