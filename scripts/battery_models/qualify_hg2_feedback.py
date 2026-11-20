"""Isolated convergence and CUDA heat-transport check of warm RC feedback.

CUDA receives an equivalent positive Joule source; this qualifies transport of
the accounted RC heat, not a native implementation of the RC state or aging.
"""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np

from scripts.hg2.thermal_fixture import fixture
from scripts.hg2.thermal_network import ThermalNetwork
from .hg2_feedback import dissipative_feedback, warm_parameters
from .heat_bridge import replay_interval_energy
from .sources import save,digest


def qualify(output,profile_path,binary):
    output.mkdir(parents=True,exist_ok=False)
    (output/'source.py').write_text(Path(__file__).read_text())
    profile=json.loads(profile_path.read_text())
    mesh_path=Path('data/development/hg2-rc-heat-bridge-20261119-r3/cuda.json')
    mesh=json.loads(mesh_path.read_text());network=ThermalNetwork(mesh)
    selected=json.loads(Path('examples/battery-models/lg-inr18650hg2-v1.json').read_text())

    def replay(step):
        t=np.arange(0.,300.+step/2,step)
        i=np.interp(t,[0,60,120,180,240,300],[0,4,4,-3,-3,0])
        bath=np.full_like(t,298.15)
        soc=.5+np.r_[0.,np.cumsum(np.diff(t)*(i[:-1]+i[1:])/7200)]/3
        core=bath.copy()
        for iteration in range(20):
            heat=dissipative_feedback(profile,t,i,soc,core)
            fields,balance=replay_interval_energy(network,t,heat['heat_j'],bath,298.15)
            change=np.max(abs(fields['HG2']-core));core=fields['HG2']
            if change<1e-8:break
        if change>=1e-8:raise ValueError('Synthetic thermal feedback failed')
        return t,i,soc,core,fields,balance,heat

    coarse=replay(1.);fine=replay(.5)
    t,i,soc,core,fields,balance,heat=fine
    convergence=max(float(np.max(abs(coarse[4][name]-curve[::2]))) for name,curve in fields.items())
    r0,r1,_,_=warm_parameters(profile,soc,core)
    power=i*i*r0+heat['rc']['voltage_v']**2/r1
    reference_r=.04604671
    equivalent_i=np.sqrt(power/reference_r)
    scene=fixture(duration=300.,bath_h=25.,bath_k=298.15,initial_k=298.15,
        resistance=reference_r,current_profile=np.c_[t,equivalent_i].tolist(),
        bath_profile=[[0.,298.15],[300.,298.15]],contact_scale=selected['thermal']['contents_contact_scale'])
    scene['simulation']['output_interval_s']=.5
    scene['metadata']['purpose']='Isolated RC heat mapped to equivalent Joule source; not native RC state or experimental fitting'
    save(output/'contract.json',scene)
    with (output/'cuda.log').open('x') as log:
        subprocess.run([str(binary),str(output/'contract.json'),str(output/'cuda.json')],check=True,stdout=log,stderr=subprocess.STDOUT)
    raw=json.loads((output/'cuda.json').read_text())
    actual=np.array([row['temperature_k'] for row in raw['samples']])
    if len(actual)!=len(t):raise ValueError('Unexpected CUDA output clock')
    errors={name:float(np.max(abs(network.face(actual,name)-curve))) for name,curve in fields.items()}
    mapped_energy=reference_r*np.sum(np.diff(t)*(equivalent_i[:-1]**2+equivalent_i[:-1]*equivalent_i[1:]+equivalent_i[1:]**2)/3)
    mapping_fraction=abs(mapped_energy/heat['heat_j'].sum()-1)
    residual=float(np.max(abs(balance['residual_j'])))
    rc_residual=float(np.max(abs(heat['rc']['residual_j'])))
    native_residual=max(abs(row['thermal_residual_j']) for row in raw['samples'])
    passed=max(errors.values())<.01 and convergence<.01 and mapping_fraction<.001 and max(residual,native_residual,rc_residual)<1e-5
    save(output/'checks.json',dict(accepted=passed,cuda_vs_rc_reference_k=errors,
        halved_interval_delta_k=convergence,mapped_source_relative_energy_error=mapping_fraction,
        thermal_residual_j=residual,rc_residual_j=rc_residual,cuda_residual_j=native_residual,
        profile=str(profile_path),profile_sha256=digest(profile_path),binary_sha256=digest(binary),mesh_sha256=digest(mesh_path),
        code_sha256={n:digest(Path(__file__).with_name(n)) for n in ('qualify_hg2_feedback.py','hg2_feedback.py','heat_bridge.py','polarization.py')},
        scope='Synthetic positive dissipative RC heat into real CUDA steel/core; no native electrical/aging or experimental qualification'))
    if not passed:raise AssertionError('Numerical feedback transport check failed')
    print((output/'checks.json').read_text(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path)
    p.add_argument('--profile',type=Path,required=True);p.add_argument('--binary',type=Path,required=True)
    a=p.parse_args();qualify(a.output,a.profile,a.binary)
