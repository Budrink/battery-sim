"""Unshifted native/FSRI diagnostic; never changes trajectories or fit scores."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2] / 'scripts'))
from fsri30_data import load

experiment, _ = load()
for name in sys.argv[1:]:
    folder = ROOT / name
    rows = []
    for line in (folder / 'trajectory.jsonl').open():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            break
        if 'batteries' in row:
            rows.append({k: row[k] for k in
                         ['time_s', 'shells_c', 'batteries', 'venting']})
    t = np.array([r['time_s'] for r in rows])
    shell = {c: np.array([r['shells_c'][c + ':case:+x'] for r in rows])
             for c in ['B10', 'B17']}
    et = experiment['time_s']
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), constrained_layout=True)
    for ax, cell, tc in zip(axes[0], ['B10', 'B17'], ['T5', 'T4']):
        ax.plot(et, experiment[tc + '_k'] - 273.15, color='tab:orange', label=tc + ' experiment')
        ax.plot(t, shell[cell], color='tab:green', label=cell + ' shell +x')
        ax.set(xlim=(1650, 2220), ylabel='Temperature, C', xlabel='Physical time, s', title=cell + ' / ' + tc)
        ax.legend()
    ax = axes[1, 0]
    ax.plot(et, experiment['T5_k'] - 273.15, color='tab:orange', label='T5 experiment')
    ax.plot(t, shell['B10'], color='tab:green', label='B10 shell +x')
    ax.set(xlim=(1650, 1760), ylim=(150, 195), xlabel='Physical time, s', ylabel='Temperature, C', title='Before first burst')
    ax.legend(loc='upper left')
    ax = axes[1, 1]
    vent = [r.get('venting', {}).get('B10:case:+z', {}).get('open_area_m2', 0) * 1e6 for r in rows]
    ax.plot(t, vent, label='Open valve area', color='tab:blue')
    opened = next((i for i, area in enumerate(vent) if area > 1e-6), None)
    if opened is not None:
        ax.axvline(t[opened], color='tab:blue', linestyle=':')
        lo, hi = t[opened] - 100, min(t[-1], t[opened] + 150)
        ax.set_xlim(lo, hi)
        local_area = np.asarray(vent)[(t >= lo) & (t <= hi)]
        ax.set_ylim(0, max(1e-5, float(local_area.max()) * 1.2))
        ax.set_title(f'First sampled vent: {shell["B10"][opened]:.2f} C at {t[opened]:.1f} s')
    ax.set(xlabel='Physical time, s', ylabel='Open valve area, mm2')
    ax2 = ax.twinx()
    ax2.plot(t, shell['B10'], color='tab:green', alpha=.7)
    ax2.axhspan(125, 135, color='tab:green', alpha=.1)
    ax2.set(ylabel='B10 shell, C', ylim=(100, 155))
    for ax in axes.flat:
        ax.grid(alpha=.25)
    fig.suptitle(name + '\nCandidate, physical time; shell +x is an unconfirmed thermocouple proxy')
    fig.savefig(folder / 'calibration-detail.png', dpi=150)
    plt.close(fig)
