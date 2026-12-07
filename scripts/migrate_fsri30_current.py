#!/usr/bin/env python3
"""Migrate the selected FSRI 30-cell fixture to the current editor/runtime.

The source and its fitted gas routes are never overwritten.  The cell identity
in the FSRI experiment is not established, so no HG2 or other identified-cell
chemistry is substituted.  The FSRI catalog's electrical resistance is an
explicit engineering proxy, not an experimentally calibrated FSRI property.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'examples/contracts/fsri30-selfheat-selected-059.json'
PRESET = ROOT / 'examples/contracts/batteries/fsri30-18650-selfheat059.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    target = args.output.resolve()
    if target in {SOURCE.resolve(), PRESET.resolve(), (ROOT / 'examples/contracts/module-4x4.json').resolve()}:
        raise ValueError('Protected input cannot be an output')
    experiment = json.loads(SOURCE.read_text())
    preset = json.loads(PRESET.read_text())
    if experiment.get('format') != 'battery-sim.experiment' or experiment.get('version') != 2:
        raise ValueError('Unexpected source contract')
    batteries = experiment['assembly']['batteries']
    models = experiment['battery_models']
    if len(batteries) != 30 or len(models) != 1 or any(b['model_id'] != models[0]['id'] for b in batteries):
        raise ValueError('Unexpected source battery mapping')
    if models[0]['geometry'] != preset['geometry']:
        raise ValueError('FSRI electrical proxy geometry differs from the fixture')
    if 'electrical' in models[0]['contents']:
        raise ValueError('Source already has an electrical law')
    models[0]['contents']['electrical'] = copy.deepcopy(preset['contents']['electrical'])
    network = experiment['assembly']['gas_network']
    if network.get('mass_backend') != 'cuda_network' or network.get('network_integrator') != 'averaged':
        raise ValueError('Unexpected source gas-network integration')
    experiment['id'] = 'fsri30-selfheat059-current-v2'
    experiment['name'] = 'FSRI30 selected 059 — current runtime candidate'
    meta = experiment.setdefault('metadata', {})
    meta['migration'] = {
        'source': str(SOURCE.relative_to(ROOT)), 'source_sha256': digest(SOURCE),
        'electrical_proxy_source': str(PRESET.relative_to(ROOT)), 'electrical_proxy_sha256': digest(PRESET),
        'notes': 'Selected 059 thermal/chemical parameters, physical time and explicit fixture routes retained. '
                 'Added the FSRI catalog electrical proxy. Gas transport follows the common runtime policy. '
                 'FSRI cell identity is unconfirmed; no identified-cell chemistry was substituted. '
                 'Current-core trajectory requires fresh qualification.',
        'status': 'candidate_not_revalidated',
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('x') as stream:
        json.dump(experiment, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    print(f'Created {target} (candidate; source preserved)')

if __name__ == '__main__':
    main()
