"""Frozen-circuit cutoff check on exposed NCR references, no lifetime fitting.

The old fresh profile uses an initial 1C discharge capacity as its SOC axis.
This experiment deliberately reports domain exhaustion separately from 2.5 V;
neither that axis nor finite-rest voltage is asserted to be physical inventory.
"""
import argparse
import json
from pathlib import Path
import shutil

import h5py
import numpy as np

from .ncr18650b import Source
from .sources import save, digest
from .state_aging_pair import BASE
from .voltage_cutoff import constant_current


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    profile = Path('examples/battery-models/panasonic-ncr18650b-fresh-electrical-v1.json')
    model = json.loads(profile.read_text())['parameters']
    source = Source(Path('data/experiments/panasonic-ncr18650b-vvirtual-v1'),
                    Path('data/model-registry/splits/panasonic-ncr18650b-vvirtual-v1-v1.json'))
    save(output/'plan.json', dict(profile=str(profile), profile_sha256=digest(profile),
        cells=['2_079', '2_081'], final_opened=False, parameters_fitted=False,
        capacity_axis_ah=model['c20_discharge_capacity_ah'], native_installed=False,
        input='Median measured reference CC; second full discharge; nominal protocol cutoff 2.5V',
        initial_state='SOC coordinate1, zero RC after preceding full-charge rest; conditional boundary, not lifetime replay',
        limitations=['Fresh parameter extrapolation, not an aged-cell fit',
                    'Existing capacity axis is initial1C usable capacity, not measured total stock',
                    'Measured current fluctuations replaced by median, errors recorded',
                    'Rest measured at experimental cutoff differs from rest after predicted cutoff; do not shift either clock']))
    for name in ('ncr_cutoff_response.py', 'voltage_cutoff.py', 'polarization.py'):
        shutil.copyfile(Path(__file__).with_name(name), output/name)
    rows = []; plots = []
    for cell in ('2_079', '2_081'):
        raw = source.checked(cell)
        metadata_path = BASE/'L224'/'sources'/(cell+'.json')
        data = json.loads(metadata_path.read_text())
        if digest(raw) != data['source_sha256']:
            raise ValueError('Metadata raw identity mismatch')
        tests = {t['test']: t for t in data['tests']}
        with h5py.File(raw, 'r') as f:
            for ref in (data['references'][0], data['references'][-1]):
                repeat = tests[ref['test']]['capacity_repeats'][1]
                g = f['tests'][f"test_{ref['test']:04}"]
                t, i, v = [g[k][:].astype(float) for k in ('test_time', 'current', 'voltage')]
                first = int(np.searchsorted(t, repeat['start_s']))
                last = int(np.searchsorted(t, repeat['end_s']))
                if t[first] != repeat['start_s'] or t[last] != repeat['end_s']:
                    raise ValueError('Reference endpoint mismatch')
                current = float(np.median(i[first:last+1]))
                max_delta = float(np.max(abs(i[first:last+1]-current)))
                if max_delta > .01:
                    raise ValueError('Reference is not sufficiently constant current')
                preceding = first
                while preceding > 0 and abs(i[preceding-1]) < .01:
                    preceding -= 1
                end = last+1
                while end < len(t) and abs(i[end]) < .01: end += 1
                run = constant_current(model, current, 5000., capacity_ah=model['c20_discharge_capacity_ah'], cutoff_v=2.5)
                fine = constant_current(model, current, 5000., capacity_ah=model['c20_discharge_capacity_ah'], cutoff_v=2.5, sample_s=.5)
                rest = constant_current(model, 0., 300., capacity_ah=model['c20_discharge_capacity_ah'],
                    initial_soc=run['final_soc'], initial_polarization_v=run['final_polarization_v'])
                observed_s = float(t[last]-t[first])
                predicted_at_observed = float(np.interp(observed_s, run['time_s'], run['voltage_v'])) if observed_s <= run['elapsed_s'] else None
                row = dict(cell=cell, test=ref['test'], day=ref['absolute_day']-data['references'][0]['absolute_day'],
                    raw_sha256=data['source_sha256'], metadata_sha256=digest(metadata_path),
                    measured_capacity_ah=ref['capacity_ah'], measured_duration_s=observed_s,
                    measured_cutoff_v=float(v[last]), current_a=current, max_current_delta_a=max_delta,
                    preceding_rest_s=float(t[first]-t[preceding]),
                    cc_vs_measured_capacity_ah=float(-current*observed_s/3600-ref['capacity_ah']),
                    predicted_event=run['event'], predicted_event_s=run['elapsed_s'],
                    predicted_endpoint_v=float(run['voltage_v'][-1]),
                    predicted_capacity_to_voltage_cutoff_ah=run['delivered_ah'] if run['event']=='voltage_cutoff' else None,
                    predicted_v_at_experimental_cutoff=predicted_at_observed,
                    predicted_rest300_v=float(rest['voltage_v'][-1]),
                    observed_rest300_v=float(np.interp(300., t[last+1:end]-t[last], v[last+1:end])),
                    resolution_event_difference_s=abs(run['elapsed_s']-fine['elapsed_s']),
                    energy_residual_j=run['energy_residual_j'], rest_energy_residual_j=rest['energy_residual_j'],
                    rc_max_interval_residual_j=run['branch_max_interval_residual_j'],
                    irreversible_damage_inferred=False)
                rows.append(row)
                plots.append((row, t[first:end]-t[first], v[first:end], run, rest))
                print(json.dumps(row), flush=True)
    save(output/'report.json', dict(rows=rows, qualification='Frozen fresh-circuit diagnostic only',
        conclusion='Observation distinguishes voltage cutoff from model-domain exhaustion. Old empirical1C capacity/OCV axis is not qualified for physical stock inference. No lifetime or final validation claimed.'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for ax, (r, t, v, run, rest) in zip(axes.flat, plots):
        ax.plot(t, v, label='Measured CC + rest', lw=1)
        ax.plot(run['time_s'], run['voltage_v'], label='Inherited fresh circuit', lw=1)
        ax.plot(run['elapsed_s']+rest['time_s'], rest['voltage_v'], '--', label='Rest after model endpoint', lw=1)
        ax.axhline(2.5, color='grey', ls=':'); ax.set_title(f"{r['cell']}, day {r['day']:.1f}: {r['predicted_event']}")
        ax.set_xlabel('Seconds from measured discharge onset'); ax.set_ylabel('Terminal voltage, V'); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(output/'comparison.png', dpi=150); plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('output', type=Path)
    run(p.parse_args().output)
