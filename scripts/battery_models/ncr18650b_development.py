"""Evaluate an already frozen NCR protocol law on development cells, without fitting.

This is deliberately not a final-validation entry point. Final physical cells
remain accessible only through a predeclared validation plan and access receipt.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .ncr18650b import MODEL
from .sources import digest, save


def evaluate(profile_path, series, output):
    raw = json.loads(profile_path.read_text())
    model = raw.get('parameters', raw)
    if model.get('model_id') != MODEL:
        raise ValueError('Incompatible cell model')
    profile_sha = digest(profile_path)
    manifest = json.loads((series/'manifest.json').read_text())
    selected = [r for r in manifest['cases'] if r['protocol'] == model['protocol']]
    if not selected:
        raise ValueError('No matching development protocol')
    # Check roles before opening any case, including a manifest with mixed roles.
    if any(r['split'] != 'development_check' for r in selected):
        raise ValueError('Only development cells allowed; final and fit cells refused')
    if any(r['id'] in model['training_cells'] for r in selected):
        raise ValueError('Training cell cannot become a development check')
    output.mkdir(parents=True, exist_ok=False)
    (output/'source.py').write_text(Path(__file__).read_text())
    save(output/'frozen-input.json', dict(profile=str(profile_path), sha256=profile_sha,
        series=str(series), manifest_sha256=digest(series/'manifest.json')))
    reports, curves = {}, []
    for row in selected:
        path = series/(row['id']+'.json')
        if digest(path) != row['derived_sha256']:
            raise ValueError('Prepared case changed')
        case = json.loads(path.read_text())
        if (case['model_id'] != MODEL or case['protocol'] != model['protocol'] or
                case['split'] != 'development_check' or case['id'] != row['id'] or
                case['condition'] != model['condition']):
            raise ValueError('Case identity, role or physical condition mismatch')
        refs = case['references']
        q = np.array([r['positive_nominal_charges'] for r in refs])
        y = np.array([r['capacity_ah'] for r in refs])
        if (len(q) < 2 or not np.isfinite(q).all() or not np.isfinite(y).all() or
                q[0] != 0 or np.any(np.diff(q) < 0) or np.any(y <= 0)):
            raise ValueError('Invalid reference capacity or exposure')
        pred = y[0]*np.exp(-model['a']*(q/1000)**model['power'])
        error = (pred-y)/y[0]
        reports[case['id']] = dict(split=case['split'], reference_count=len(q),
            rmse_fraction=float(np.sqrt(np.mean(error**2))),
            max_abs_fraction=float(np.max(abs(error))), bias_fraction=float(np.mean(error)),
            initial_capacity_ah=float(y[0]), final_measured_capacity_ah=float(y[-1]),
            final_predicted_capacity_ah=float(pred[-1]), elapsed_days=refs[-1]['days'])
        curves.append(dict(id=case['id']+' / '+model['protocol'], split=case['split'],
            cycle_count=q.tolist(), measured_capacity_ah=y.tolist(), predicted_capacity_ah=pred.tolist(),
            rmse_fraction=reports[case['id']]['rmse_fraction']))
    if digest(profile_path) != profile_sha:
        raise ValueError('Profile changed during evaluation')
    save(output/'report.json', dict(model_id=MODEL, protocol=model['protocol'],
        parameters_unchanged=True, profile_sha256=profile_sha, final_validation_opened=False,
        cases=reports, qualification='development check, not final validation'))
    save(output/'status.json', dict(kind='cycle_aging', model=MODEL, run=output.name,
        x_axis_label='Accepted positive charge / original 3.25 Ah', status='development check complete',
        stage=model['protocol']+' frozen protocol law', holdout='Final physical cells remain sealed',
        assessment='No parameter adjustment; only initial reference capacity initializes each cell', cases=curves))
    print(json.dumps(reports, indent=2), flush=True)
    return reports


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('profile', 'series', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    evaluate(args.profile, args.series, args.output)
