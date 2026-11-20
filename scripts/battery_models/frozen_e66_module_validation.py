"""Frozen, whole-file E66 module final checks; no fitting or time shifts."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from .e66_module_response import replay
from .e66_module_audit import audit
from .matlab_tables import read_tables
from .frozen_aging_validation import content_hash
from .frozen_turnigy_validation import verify
from .sources import digest, save


def full_input(raw):
    finite = np.logical_and.reduce([np.isfinite(v) for v in raw.values()])
    # Only the known all-column empty final spreadsheet row may be excluded.
    empty_last = all(np.isnan(v[-1]) for v in raw.values())
    if not np.all(finite[:-1]) or (not finite[-1] and not empty_last):
        raise ValueError('Invalid interior/partial row; no finite prefix substituted')
    return ({k: v[:-1] for k, v in raw.items()}, 1) if empty_last else (raw, 0)


def prepare(profile, destination, output):
    value = json.loads(profile.read_text())
    if value['model_id'] != 'lg-e66' or value['kind'] != 'fixture_response':
        raise ValueError('E66 fixture response required')
    root = Path('data/experiments/lg-e66-mcmaster-v1')
    split = Path('data/model-registry/splits/lg-e66-mcmaster-v1-v1.json')
    files = [r for r in json.loads(split.read_text())['files']
             if '/Module Data/' in r['path'] and r['role'] == 'final_validation']
    if len(files) != 2:
        raise ValueError('Expected preparation and fast-charge final files')
    for receipt in destination.glob('*.access.json'):
        if set(json.loads(receipt.read_text()).get('files', [])).intersection(r['path'] for r in files):
            raise ValueError('Module final data already exposed')
    readme = root/'raw/2-Readme - Module.txt'
    code = ['frozen_e66_module_validation.py', 'e66_module_response.py', 'e66_module_audit.py',
            'matlab_tables.py', 'sources.py', 'frozen_aging_validation.py', 'frozen_turnigy_validation.py']
    plan = dict(model_id='lg-e66', source=str(root), profile_path=str(profile), profile_sha256=digest(profile),
        policy_path=str(split), policy_sha256=digest(split), readme=str(readme), readme_sha256=digest(readme),
        files=files, output=str(output), code={str(Path(__file__).with_name(n)): digest(Path(__file__).with_name(n)) for n in code},
        scope='Frozen CP-only reduced response transferred to two previously sealed whole module protocols',
        initialization='Each file starts at its first measured mean surface temperature; core assumed equal. No cross-file state bridging or hidden elapsed-time reconstruction.',
        acceptance=dict(rmse_k_max=2., max_abs_k_max=5., normalized_energy_residual_max=1e-9),
        source_policy='No sorting/filling/prefix selection; only one wholly NaN final spreadsheet row allowed; original 1s clock',
        limits=['Conditioned initial state and measured plate/ambient; not a full module model or absolute calorimetry',
                'Preparation and fast charge belong to one experimental sequence, not two independent cells',
                'Current/counter source audit reported separately; no closed electrochemical qualification'],
        after_opening='No refit during this validation; future refits cannot reuse independent status',
        created_at=datetime.now(timezone.utc).isoformat())
    destination.mkdir(parents=True, exist_ok=True)
    path = destination/(content_hash(plan)+'.json')
    with path.open('x') as stream:
        json.dump(plan, stream, indent=2); stream.write('\n')
    return path


def execute(path):
    plan = verify(path)
    output = Path(plan['output']); output.mkdir(parents=True, exist_ok=False)
    save(output/'plan.json', plan)
    frozen = output/'frozen-profile.json'; frozen.write_bytes(Path(plan['profile_path']).read_bytes())
    if digest(frozen) != plan['profile_sha256']:
        raise ValueError('Profile changed before access')
    archive = output/'frozen-source'; archive.mkdir()
    for name, expected in plan['code'].items():
        target = archive/Path(name).name; target.write_bytes(Path(name).read_bytes())
        if digest(target) != expected:
            raise ValueError('Code changed before access')
    receipt = dict(plan=str(path), files=[r['path'] for r in plan['files']],
                   opened_at=datetime.now(timezone.utc).isoformat(), meaning='All listed targets spent, including decode failures')
    with path.with_suffix('.access.json').open('x') as stream:
        json.dump(receipt, stream, indent=2); stream.write('\n')
    save(output/'observation-access.json', receipt)
    parameters = list(json.loads(frozen.read_text())['parameters'].values())
    status = dict(kind='thermal', model='LG E66 frozen module validation', run=output.name, status='running',
        stage=plan['scope'], assessment='Frozen coefficients; no optimization',
        holdout='Both module final files opened for this evaluation',
        thermal_description='Pouch module: reduced core/surface response; measured plate boundary; conditional initial state',
        thermal_plot_title='E66: frozen final protocol', measured_label='Mean of nine surface thermocouples',
        sensor_label='Frozen model surface', core_label='Effective contents', bath_label='Measured cooling plate', cases=[])
    save(output/'status.json', status)
    reports = {}
    for row in plan['files']:
        source = Path(plan['source'])/row['path']
        try:
            raw, schema = read_tables(source)
            data, excluded = full_input(raw)
            states, target, plate, residual = replay(parameters, data)
            error = states[:, 1]-target
            metrics = dict(rmse_k=float(np.sqrt(np.mean(error**2))), max_abs_k=float(abs(error).max()),
                bias_k=float(np.mean(error)), normalized_energy_residual=float(residual),
                observed_peak_c=float(target.max()), predicted_peak_c=float(states[:, 1].max()),
                observed_peak_time_s=float(data['RecordingTime'][np.argmax(target)]),
                predicted_peak_time_s=float(data['RecordingTime'][np.argmax(states[:, 1])]),
                surface_excursion_k=float(np.ptp(target)), rows=len(target), excluded_nan_suffix_rows=excluded,
                source_audit=audit(raw), schema=schema)
            gates = {k: metrics[k] <= v for k, v in ((key.removesuffix('_max'), value) for key, value in plan['acceptance'].items())}
            metrics.update(gates=gates, accepted=all(gates.values()))
            t = data['RecordingTime']; ids = np.unique(np.linspace(0, len(t)-1, min(2000, len(t))).astype(int))
            status['cases'].append(dict(id=source.stem, split='Frozen final protocol',
                description=f"RMS {metrics['rmse_k']:.2f} K; max {metrics['max_abs_k']:.2f} K; accepted={metrics['accepted']}",
                time_s=t[ids].tolist(), measured_c=target[ids].tolist(), predicted_c=states[ids, 1].tolist(),
                core_c=states[ids, 0].tolist(), bath_c=plate[ids].tolist(), current_a=data['AVL_Current'][ids].tolist()))
            np.savez_compressed(output/(source.stem+'.npz'), time_s=t, measured_c=target, states_c=states,
                                current_a=data['AVL_Current'], plate_c=plate)
        except (ValueError, KeyError) as error:
            metrics = dict(accepted=False, error=str(error), scope='Whole protocol failed; no prefix substituted')
        reports[row['path']] = metrics
        save(output/'status.json', status)
        save(output/'report.json', dict(complete=False, cases=reports))
        print(source.name, {k: v for k, v in metrics.items() if k not in ('schema', 'source_audit')}, flush=True)
    unchanged = digest(Path(plan['profile_path'])) == plan['profile_sha256']
    result = dict(complete=True, accepted=unchanged and all(r['accepted'] for r in reports.values()),
        parameters_unchanged=unchanged, plan=str(path), scope=plan['scope'], cases=reports,
        native_installed=False, absolute_material_qualification=False)
    status.update(status='frozen validation passed' if result['accepted'] else 'frozen validation failed',
                  assessment='No refit; results are scoped to this reduced, boundary-conditioned response')
    save(output/'report.json', result); save(output/'status.json', status)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    p = sub.add_parser('prepare')
    for name in ('profile', 'destination', 'output'):
        p.add_argument(name, type=Path)
    p = sub.add_parser('execute'); p.add_argument('plan', type=Path)
    args = parser.parse_args()
    print(prepare(args.profile, args.destination, args.output) if args.action == 'prepare' else execute(args.plan)['accepted'])
