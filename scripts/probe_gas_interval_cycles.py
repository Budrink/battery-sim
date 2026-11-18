#!/usr/bin/env python3
"""Four-node cyclic diagnostics, NOT a production transport implementation.

All failures are retained. The reference uses refined physical substeps only
as an oracle; the candidate uses one graded collocation interval and one
endpoint draw. CPU coefficient cost includes conditional face-current maps.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from probe_gas_large_step import Fixture, collocation, dae_reference


def fixtures():
    ring = [(0,1),(1,2),(2,3),(3,0)]
    cases = [
        Fixture('ring_pressure', [300]*4, [4,1,1,1]),
        Fixture('ring_hot', [873.15,298.15,298.15,298.15], [1]*4),
        Fixture('ring_unequal', [600,400,300,300], [3,1,1,1], volumes=[.5,1,2,4]),
        Fixture('multiple_cycles_LTE', [873.15,298.15,298.15,298.15], [4,1,1,1], capacity=100.),
        Fixture('blocked', [873.15,298.15,298.15,298.15], [4,1,1,1], blocked=True),
    ]
    for f in cases[:3]: f.edges = ring
    cases[3].edges = ring+[(0,2),(1,3)]
    return cases


def run(output, scale):
    output.mkdir(parents=True, exist_ok=False)
    times = np.array([.005,.025,.1,.2])
    with (output/'results.jsonl').open('w') as log:
        def record(item):
            line=json.dumps(item,allow_nan=False);print(line,flush=True)
            log.write(line+'\n');log.flush()
        for f in fixtures():
            f.k *= scale
            start=time.monotonic()
            try:
                refs=[dae_reference(f,times,tol) for tol in (1e-6,1e-8)]
                error=float(np.max(abs(refs[0]-refs[1])/refs[1]))
                if error>1e-4:raise RuntimeError(f'Reference not converged: {error:g}')
                record(dict(case=f.name,reference_relative_difference=error,reference_wall_s=time.monotonic()-start))
                np.savez(output/(f.name+'-reference.npz'),time=times,state=refs[1],initial=f.initial)
            except Exception as e:
                record(dict(case=f.name,reference_failed=str(e)));continue
            for i,dt in enumerate(times):
                start=time.monotonic();d={}
                try:
                    candidate=collocation(f,f.initial,dt,7,d,time_power=2,bridge_diagnostics=True)
                    tc,pc=f.observables(candidate);tr,pr=f.observables(refs[1][:,i])
                    record(dict(case=f.name,method='graded7',conductance_scale=scale,dt_s=float(dt),
                        initial=f.initial.tolist(),candidate=candidate.tolist(),solid_capacity=f.cs.tolist(),volumes=f.v.tolist(),
                        temperature_k=tc.tolist(),reference_k=tr.tolist(),reference_pressure=pr.tolist(),
                        max_temperature_relative_error=float(max(abs(tc-tr)/tr)),
                        max_pressure_relative_error=float(max(abs(pc-pr)/pr)),
                        wall_s=time.monotonic()-start,**d))
                except Exception as e:
                    record(dict(case=f.name,method='graded7',dt_s=float(dt),failed=str(e),wall_s=time.monotonic()-start))
        record(dict(production_enabled=False,scope='Cyclic conditional mean currents; variance, kinetic feedback and full-network cost not qualified'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--conductance-scale',type=float,default=1.)
    args=p.parse_args()
    if not np.isfinite(args.conductance_scale) or args.conductance_scale<=0:p.error('Invalid conductance scale')
    run(args.output,args.conductance_scale)
