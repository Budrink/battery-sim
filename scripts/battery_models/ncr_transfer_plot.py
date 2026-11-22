"""Plot frozen transfer errors and representative original capacity histories."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot(folder):
    reports = json.loads((folder / 'report.json').read_text())
    summary = json.loads((folder / 'summary.json').read_text())
    protocols = summary['protocols']
    labels = list(protocols)
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(11, max(6, len(labels) * .25)))
    ax.barh(y, [protocols[k]['rmse_ah'] for k in labels], label='RMS error')
    ax.plot([protocols[k]['max_abs_ah'] for k in labels], y, '|', color='#c0392b',
            markersize=9, label='Maximum absolute error')
    ax.axvline(.1, color='black', linestyle='--', linewidth=1, label='0.1 Ah tolerance')
    ax.set_yticks(y, [f'{k} ({len(protocols[k]["cells"])} cells)' for k in labels])
    ax.invert_yaxis()
    ax.set_xlabel('Capacity error, Ah — second reference discharges')
    ax.set_title(summary.get('title','Frozen NCR r12 transfer: common coefficients unchanged')+'\n'
                 f'{summary["evaluated_cells"]}/{summary["requested_cells"]} histories evaluated; final cells sealed')
    ax.grid(axis='x', alpha=.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / 'protocol-errors.png', dpi=150)
    fig.savefig(folder / 'protocol-errors.pdf')
    plt.close(fig)

    by_cell = {r['cell']: r for r in reports}
    # Explicit examples show both agreement and failure, including the two
    # original fitted protocols. No selecting only attractive trajectories.
    examples = ['2_009', '2_117', '2_081', '2_013', '2_018', '2_042']
    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    for ax, cell in zip(axes.flat, examples):
        if cell not in by_cell:
            ax.text(.5, .5, f'{cell}: unavailable', ha='center')
            continue
        report = by_cell[cell]
        rows = [r for r in report['predictions'] if r['repeat'] == 1]
        days = [r['day'] for r in rows]
        measured = np.array([r['capacity_ah'] for r in rows])
        ax.fill_between(days, measured - .1, measured + .1, color='#3478ae', alpha=.12)
        ax.plot(days, measured, 'o-', markersize=3, color='#3478ae', label='Measured ±0.1 Ah')
        ax.plot(days, [r['predicted_capacity_ah'] for r in rows], color='#d26b21', label=summary.get('model_label','Frozen r12'))
        ax.set_title(f'{cell} / {report["protocol"]} — RMS {report["second"]["rmse_ah"]:.3f} Ah')
        ax.set(xlabel='Days since first reference (original elapsed time)', ylabel='Capacity, Ah')
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle('Conditional transfer: initial transport characterized per cell; no aging refit')
    fig.tight_layout()
    fig.savefig(folder / 'representative-histories.png', dpi=150)
    fig.savefig(folder / 'representative-histories.pdf')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('assessment', type=Path)
    plot(parser.parse_args().assessment)
