"""Independent continuous-time RK45 check of the reduced E66 module response."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from scipy.integrate import solve_ivp

from .e66_module_joint import load_cases, simulate
from .sources import save, digest


def run(root, output):
    output.mkdir(parents=True, exist_ok=False)
    (output/'source.py').write_bytes(Path(__file__).read_bytes())
    profile = json.loads((root/'candidate.json').read_text())
    parameters = np.array(list(profile['parameters'].values()))
    electrical = json.loads((root/'electrical-profile.json').read_text())
    cases = load_cases(Path('data/experiments/lg-e66-mcmaster-v1'),
                       Path('data/model-registry/splits/lg-e66-mcmaster-v1-v1.json'), electrical)
    results = {}
    for case in cases:
        if case['path'].name not in ('20240323_Fast_Charge.mat', '20240207_1.5C_CP_Loss.mat'):
            continue
        data = case['data']; states, target, plate, _ = simulate(parameters, case)
        t = data['RecordingTime']; current = data['AVL_Current']; ambient = data['Ambient']
        branches = case['polarization_basis']['branches']
        a, b, c, d, heat, gain, scale = parameters; capacity = b/a
        initial = np.r_[target[0], target[0], np.zeros(len(branches)+2)]

        def rhs(when, state):
            i = np.interp(when, t, current)
            tb = np.interp(when, t, plate); ta = np.interp(when, t, ambient)
            js = state[2:2+len(branches)]
            q = i*i+gain*sum(br['ratio']*scale*j*np.arcsinh(j/scale) for br, j in zip(branches, js))
            cool = c*(state[1]-tb)+d*(state[1]-ta)
            return np.r_[-a*(state[0]-state[1])+heat*q, b*(state[0]-state[1])-cool,
                         [(i-j)/br['tau'] for br, j in zip(branches, js)], capacity*heat*q, cool]

        started = time.monotonic()
        reference = solve_ivp(rhs, (t[0], t[-1]), initial, t_eval=t, rtol=2e-8, atol=1e-9, max_step=.25)
        if not reference.success:
            raise ValueError(reference.message)
        residual = reference.y[-2]-reference.y[-1]-(capacity*(reference.y[0]-initial[0])+(reference.y[1]-initial[1]))
        difference = reference.y[:2].T-states
        results[case['path'].name] = dict(max_surface_difference_k=float(abs(difference[:, 1]).max()),
            max_core_difference_k=float(abs(difference[:, 0]).max()),
            reference_normalized_energy_residual_max=float(abs(residual).max()), wall_s=time.monotonic()-started,
            source=str(case['path']), source_sha256=digest(case['path']))
        save(output/'checks.json', dict(profile=str(root/'candidate.json'), profile_sha256=digest(root/'candidate.json'),
            cases=results, native_cuda_qualified=False,
            accepted=all(v['max_surface_difference_k'] < .05 and v['reference_normalized_energy_residual_max'] < 1e-7 for v in results.values())))
        print(case['path'].name, results[case['path'].name], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path); parser.add_argument('output', type=Path)
    args = parser.parse_args(); run(args.run, args.output)
