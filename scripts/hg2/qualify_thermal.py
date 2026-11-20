"""Qualify physical HG2 thermal replay before fitting measurements.

Run with OPENBLAS_NUM_THREADS=1. Preserves each input, CUDA trajectory,
reference error and physical capacity/balance check in a fresh directory.
"""
import argparse
import json
from pathlib import Path
import subprocess
import hashlib
import math
import numpy as np
from .thermal_fixture import fixture
from .thermal_network import ThermalNetwork


def qualify(binary, output):
    output.mkdir(parents=True, exist_ok=False)
    scenarios = {
        'pulse-bath': fixture(duration=600., current_profile=[[0,0],[20,10],[180,10],[200,-5],
                              [300,-5],[320,0],[600,0]],
                              bath_profile=[[0,298.15],[300,298.15],[360,303.15],[600,303.15]]),
        'cooling': fixture(duration=600., current=0., initial_k=308.15),
        'adiabatic': fixture(duration=120., current=3., bath_h=0.),
        'finer': fixture(duration=600., current=3., divisions=(4,32,4)),
        'base': fixture(duration=600., current=3.),
    }
    report = dict(status='running', native_binary=str(binary),
                  native_binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(), cases={})
    (output/'checks.json').write_text(json.dumps(report,indent=2)+'\n')
    endpoints = {}
    for name, scene in scenarios.items():
        input_path, trace_path = output/(name+'.json'), output/(name+'-cuda.json')
        input_path.write_text(json.dumps(scene,indent=2)+'\n')
        with (output/(name+'.log')).open('w') as log:
            subprocess.run([str(binary),str(input_path),str(trace_path)],stdout=log,stderr=subprocess.STDOUT,check=True)
        trace=json.loads(trace_path.read_text())
        network=ThermalNetwork(trace)
        times=np.array([s['time_s'] for s in trace['samples']])
        electrical=scene['cells'][0]['electrical']
        def sampled(profile,constant):
            return np.interp(times,*np.array(profile).T) if profile else np.full_like(times,constant)
        current=sampled(electrical.get('current_profile_a'),electrical.get('current_a',0.))
        bath=sampled(scene['boundaries'][0].get('temperature_profile'),298.15)
        initial=scene['cells'][0]['thermal']['initial_temperature_k']
        exact=network.replay(times,current,bath,electrical['resistance_ohm'],initial)
        actual=np.array([s['temperature_k'] for s in trace['samples']])
        error=float(np.max(abs(exact-actual)))
        sensor_error=float(np.max(abs(network.sensor(exact)-network.sensor(actual))))
        core=network.face(actual,'HG2')
        side=network.face(actual,'HG2:case:+x')
        bottom=network.face(actual,'HG2:case:-z')
        capacities={v['id']:v['capacity_j_per_k'] for v in trace['objects']}
        shell_c=sum(v for k,v in capacities.items() if k!='HG2')
        r,h=scene['cells'][0]['geometry']['dimensions_m'];t=.0002
        expected_shell_c=math.pi*((r+t)**2*(h+2*t)-r*r*h)*7800*500
        residual=max(abs(row['thermal_residual_j']) for row in trace['samples'])
        if error > .05 or residual > 1e-5 or abs(shell_c-expected_shell_c)>1e-10:
            raise AssertionError(f'{name}: thermal qualification failed: error={error}, residual={residual}')
        if name=='adiabatic':
            stored=np.array([s['stored_j'] for s in trace['samples']]);joule=np.array([s['joule_j'] for s in trace['samples']])
            if np.max(abs(stored-stored[0]-joule))>1e-7:raise AssertionError('Adiabatic calorimetry failed')
        report['cases'][name]=dict(max_node_error_k=error,max_sensor_error_k=sensor_error,
                                  max_energy_residual_j=residual,contents_capacity_j_per_k=capacities['HG2'],
                                  shell_capacity_j_per_k=shell_c,
                                  max_core_side_difference_k=float(np.max(abs(core-side))),
                                  steps=trace['steps'])
        np.savetxt(output/(name+'-temperatures.csv'),np.c_[times,core,side,bottom,network.sensor(actual)],
                   delimiter=',',header='time_s,core_k,side_k,bottom_k,reported_sensor_k',comments='')
        endpoints[name]=network.sensor(actual)
        (output/'checks.json').write_text(json.dumps(report,indent=2)+'\n')
        print(name,report['cases'][name],flush=True)
    difference=float(np.max(abs(endpoints['base']-endpoints['finer'])))
    if difference>.05:raise AssertionError(f'Mesh sensitivity {difference} K')
    report.update(status='passed',mesh_sensor_max_difference_k=difference,
                  scope='intact low-temperature thermal/Joule model; no HG2 chemistry calibration')
    (output/'checks.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--binary',type=Path,default=Path('build/hg2-charge-aging/battery_sim_thermal_replay'))
    a=p.parse_args();qualify(a.binary,a.output)
