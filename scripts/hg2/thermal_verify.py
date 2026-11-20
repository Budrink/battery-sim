"""Fresh CUDA replay of frozen thermal series candidates, without re-fitting."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from .thermal_fixture import fixture
from .thermal_network import ThermalNetwork
from .thermal_series import digest, scores
from .thermal_status import case, publish


def verify(folder, binary, selected):
    policy = json.loads((folder / 'policy.json').read_text())
    frozen = json.loads((folder / 'frozen-candidate.json').read_text())
    existing = folder / 'native-verification.json'
    reports = json.loads(existing.read_text()) if existing.exists() else {}
    for metadata in policy['cases']:
        cid = metadata['id']
        if selected and cid not in selected:
            continue
        c = dict(metadata, **dict(np.load(folder / (cid + '-input.npz'))))
        times = c['time_s']
        h = frozen['bath_h_w_per_m2_k'][str(c['bath_target_c'])]
        scene = fixture(duration=float(times[-1]), bath_h=h, initial_k=float(c['measured_k'][0]),
                        bath_k=float(c['bath_k'][0]), resistance=c['resistance_ohm'],
                        current_profile=np.c_[times, c['current_a']].tolist(),
                        bath_profile=np.c_[times, c['bath_k']].tolist())
        scene['simulation']['output_interval_s'] = 30.
        scene['metadata'].update(candidate=str(folder / 'frozen-candidate.json'), cell_id=cid,
                                 calibration_status='fresh CUDA conditioned thermal verification')
        input_path, result_path = folder / (cid + '-native.json'), folder / (cid + '-cuda.json')
        with input_path.open('x') as stream:
            json.dump(scene, stream, indent=2)
        with (folder / (cid + '-native.log')).open('x') as log:
            subprocess.run([str(binary), str(input_path), str(result_path)], check=True,
                           stdout=log, stderr=subprocess.STDOUT)
        trace = json.loads(result_path.read_text())
        native_times = np.array([s['time_s'] for s in trace['samples']])
        if len(times) != len(native_times) or np.max(abs(times - native_times)) > .001:
            raise ValueError('Native observations are not aligned with frozen source indices')
        actual = np.array([s['temperature_k'] for s in trace['samples']])
        exact = np.load(folder / (cid + '-trajectory.npz'))['predicted_k']
        network = ThermalNetwork(trace)
        error = float(np.max(abs(actual - exact)))
        energy = max(abs(s['thermal_residual_j']) for s in trace['samples'])
        if error > .05 or energy > 1e-5:
            raise AssertionError(f'{cid}: node error {error}, energy residual {energy}')
        reports[cid] = dict(status='passed', native_steps=trace['steps'], max_node_discrepancy_k=error,
                            max_energy_residual_j=energy, scores=scores(network, actual, c),
                            binary_sha256=digest(binary), scenario_sha256=digest(input_path),
                            scope='conditioned thermal verification; not full-lifetime chemistry validation')
        # Keep every other case visible, replace only this case with actual CUDA.
        status = json.loads((folder / 'status.json').read_text())
        replacement = case(network, times, actual, c['current_a'], c['bath_k'], cid,
                           f"{c['split']}: fresh CUDA replay, {c['bath_target_c']} C; intact cylinder and shell", c['measured_k'])
        displayed = [replacement if old['id'] == cid else old for old in status['cases']]
        publish(folder, status='native thermal verification', stage='Frozen cross-cell candidate, fresh CUDA trajectories',
                cases=displayed, assessment=f'{cid}: CUDA difference {error:.6f} K; energy residual {energy:.2g} J. ' +
                'Other curves remain qualified fast thermal replays; chemistry unchanged.')
        (folder / 'native-verification.json').write_text(json.dumps(reports, indent=2) + '\n')
        print(cid, reports[cid], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--binary', type=Path, default=Path('build/hg2-charge-aging/battery_sim_thermal_replay'))
    p.add_argument('--cells', nargs='*')
    a = p.parse_args()
    verify(a.folder, a.binary, a.cells)
