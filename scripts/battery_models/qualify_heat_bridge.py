"""Fresh CUDA qualification of interval-energy transport, not RC chemistry."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from scripts.hg2.thermal_fixture import fixture
from scripts.hg2.thermal_network import ThermalNetwork
from .heat_bridge import replay_interval_energy
from .sources import save,digest


def qualify(output,binary):
    output.mkdir(parents=True,exist_ok=False)
    selected=json.loads(Path('examples/battery-models/lg-inr18650hg2-v1.json').read_text())
    contact=selected['thermal']['contents_contact_scale']
    # This is an isolated numerical fixture. Its h is not McMaster's boundary.
    t=np.arange(0.,301.);i=np.interp(t,[0,60,120,180,240,300],[0,4,4,-3,-3,0])
    bath=298.15+.5*np.sin(t*np.pi/300)
    r=.04604671
    scene=fixture(duration=300.,bath_h=25.,bath_k=298.15,initial_k=298.15,
        resistance=r,current_profile=np.c_[t,i].tolist(),bath_profile=np.c_[t,bath].tolist(),contact_scale=contact)
    scene['simulation']['output_interval_s']=1.
    scene['metadata']['purpose']='Numerical interval energy qualification only; no experimental fixture fit'
    save(output/'contract.json',scene)
    with (output/'cuda.log').open('x') as log:
        subprocess.run([str(binary),str(output/'contract.json'),str(output/'cuda.json')],check=True,stdout=log,stderr=subprocess.STDOUT)
    raw=json.loads((output/'cuda.json').read_text());network=ThermalNetwork(raw)
    q=r*np.diff(t)*(i[:-1]**2+i[:-1]*i[1:]+i[1:]**2)/3
    reference,balance=replay_interval_energy(network,t,q,bath,298.15)
    actual=np.array([row['temperature_k'] for row in raw['samples']])
    errors={name:float(np.max(abs(network.face(actual,name)-curve))) for name,curve in reference.items()}
    fine_t=np.arange(0.,300.001,.5);fine_i=np.interp(fine_t,t,i);fine_b=np.interp(fine_t,t,bath)
    fine_q=r*np.diff(fine_t)*(fine_i[:-1]**2+fine_i[:-1]*fine_i[1:]+fine_i[1:]**2)/3
    fine,_=replay_interval_energy(network,fine_t,fine_q,fine_b,298.15)
    convergence=max(float(np.max(abs(fine[name][::2]-reference[name]))) for name in reference)
    residual=float(np.max(abs(balance['residual_j'])))
    native_residual=max(abs(row['thermal_residual_j']) for row in raw['samples'])
    passed=max(errors.values())<.01 and convergence<.01 and max(residual,native_residual)<1e-5
    save(output/'checks.json',dict(accepted=passed,cuda_vs_interval_k=errors,halved_interval_delta_k=convergence,
        reference_residual_j=residual,cuda_residual_j=native_residual,binary_sha256=digest(binary),
        code_sha256={p.name:digest(p) for p in (Path(__file__),Path(__file__).with_name('heat_bridge.py'))},
        scope='Thermal interval-energy bridge on intact native HG2 cylinder; RC, entropy, aging physics not installed or qualified'))
    if not passed:raise AssertionError('Interval heat bridge failed; inspect checks.json')
    print((output/'checks.json').read_text(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--binary',type=Path,required=True)
    a=p.parse_args();qualify(a.output,a.binary)
