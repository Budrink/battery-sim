"""Export physical thermal series comparisons without modifying source data."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .thermal_network import ThermalNetwork


def plot(folder):
    policy = json.loads((folder / 'policy.json').read_text())
    frozen = json.loads((folder / 'frozen-candidate.json').read_text())
    mesh = json.loads((Path(frozen['qualification']) / 'base-cuda.json').read_text())
    cases = policy['cases']
    figure, axes = plt.subplots(len(cases), 2, figsize=(13, 2.5 * len(cases)), squeeze=False)
    for c, row in zip(cases, axes):
        cid = c['id']
        inputs = np.load(folder / (cid + '-input.npz'))
        predicted = np.load(folder / (cid + '-trajectory.npz'))['predicted_k']
        native = folder / (cid + '-cuda.json')
        source = 'qualified reference'
        if native.exists():
            trace = json.loads(native.read_text())
            predicted = np.array([s['temperature_k'] for s in trace['samples']])
            source = 'CUDA'
        n = ThermalNetwork(mesh, bath_scale=frozen['bath_h_w_per_m2_k'][str(c['bath_target_c'])] / 100.)
        t = inputs['time_s'] / 3600.
        row[0].plot(t, inputs['measured_k'] - 273.15, label='Measured shell NTC', color='black', lw=1)
        row[0].plot(t, n.sensor(predicted) - 273.15, label=f'Sensor / {source}', color='tab:orange')
        row[0].plot(t, n.face(predicted, 'HG2') - 273.15, label='Calculated contents', color='tab:red', alpha=.7)
        row[0].plot(t, inputs['bath_k'] - 273.15, label='Measured bath', color='tab:blue', alpha=.65)
        row[0].set_ylabel('Temperature, °C')
        row[0].set_title(f"{cid}: {c['split']}; {c['bath_target_c']} °C")
        row[1].plot(t, n.sensor(predicted) - inputs['measured_k'], color='tab:purple', label='Sensor minus measurement')
        row[1].axhline(0, color='grey', lw=.7)
        row[1].set_ylabel('Temperature residual, K')
        current = row[1].twinx()
        current.plot(t, inputs['current_a'], color='tab:green', alpha=.3)
        current.set_ylabel('Measured current, A', color='tab:green')
        for a in row:
            a.axvspan(0, 1, color='grey', alpha=.12)
            a.axvline(4, color='grey', ls='--', lw=.7)
            a.set_xlabel('Physical elapsed time, h')
            a.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    figure.suptitle('HG2: cylindrical contents + steel shell, frozen material prior\nGrey: conditioned warmup; dashed line: temporal check starts. No temperature or fitted time shifts.')
    figure.tight_layout(rect=(0, 0, 1, .98))
    figure.savefig(folder / 'thermal-series.png', dpi=140)
    plt.close(figure)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    plot(p.parse_args().folder)
