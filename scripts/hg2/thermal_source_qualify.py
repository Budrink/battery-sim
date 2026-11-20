"""Native CUDA calorimetry at fitted HG2 contacts and bath boundaries.

These are isolated current-ramp experiments, NOT a replacement of measured
current by sqrt(heat). They qualify the new linear-power integrator against the
real CUDA source/transport kernels, without installing an entropy/aging law.
"""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from .thermal_fixture import fixture
from .thermal_network import ThermalNetwork
from .thermal_series import digest


def qualify(candidate, output, binary):
    output.mkdir(parents=True, exist_ok=False)
    frozen=json.loads(candidate.read_text())
    base=json.loads((Path(frozen['qualification'])/'base-cuda.json').read_text())
    reports={}
    for temp in (25,40):
        h=frozen['bath_h_w_per_m2_k'][str(temp)]
        contact=frozen['contents_contact_scale']
        t=np.arange(0.,1801.)
        knots=[0.,300.,600.,900.,1200.,1500.,1800.]
        i=np.interp(t,knots,[0.,4.,4.,-3.,-3.,0.,0.])
        bath=np.interp(t,knots,np.array([0.,.5,0.,-.5,0.,.5,0.])+273.15+temp)
        r=.04604671
        scene=fixture(duration=1800.,bath_h=h,bath_k=temp+273.15,initial_k=temp+273.15,
                      resistance=r,current_profile=np.c_[t,i].tolist(),bath_profile=np.c_[t,bath].tolist(),
                      contact_scale=contact)
        scene['simulation']['output_interval_s']=1.
        scene['metadata']['purpose']='isolated numerical current-ramp qualification; not experimental heat fit'
        source=output/f'{temp}-native.json';result=output/f'{temp}-cuda.json'
        source.write_text(json.dumps(scene,indent=2)+'\n')
        with (output/f'{temp}-native.log').open('x') as log:
            subprocess.run([str(binary),str(source),str(result)],check=True,stdout=log,stderr=subprocess.STDOUT)
        trace=json.loads(result.read_text())
        actual=np.array([s['temperature_k'] for s in trace['samples']])
        network=ThermalNetwork(base,bath_scale=h/100.,contact_scale=contact)
        exact=network.replay(t,i,bath,r,temp+273.15)
        power,ledger=network.replay_power(t,r*i*i,bath,temp+273.15,with_ledger=True)
        errors=dict(cuda_vs_exact_joule_k=float(np.max(abs(actual-exact))),
                    cuda_vs_linear_power_k=float(np.max(abs(actual-power))),
                    cuda_energy_residual_j=max(abs(s['thermal_residual_j']) for s in trace['samples']),
                    reference_energy_residual_j=float(np.max(abs(ledger['residual_j']))),
                    conductance_change=trace['max_final_relative_conductance_change'])
        if max(errors['cuda_vs_exact_joule_k'],errors['cuda_vs_linear_power_k'])>.01 or \
           max(errors['cuda_energy_residual_j'],errors['reference_energy_residual_j'])>1e-5 or \
           errors['conductance_change']>1e-10:
            raise AssertionError(errors)
        reports[str(temp)]=errors
        print(temp, errors,flush=True)
    checks=dict(status='passed',cases=reports,candidate_sha256=digest(candidate),binary_sha256=digest(binary),
                source_sha256={str(p):digest(p) for p in (Path(__file__),Path(__file__).with_name('thermal_network.py'),
                                                        Path(__file__).with_name('thermal_fixture.py'))},
                scope='Native cylinder thermal operator and linear-power numerical replay; not native entropy/aging implementation')
    (output/'checks.json').write_text(json.dumps(checks,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('candidate',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--binary',type=Path,default=Path('build/hg2-charge-aging/battery_sim_thermal_replay'))
    a=p.parse_args();qualify(a.candidate,a.output,a.binary)
