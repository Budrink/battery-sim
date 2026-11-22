"""Frozen r12 transfer screen across all unsealed, local NCR histories.

Only initial first-repeat transport is characterized. No aging/common-circuit
coefficients are fitted. Input refusals remain in the coverage denominator.
"""
import argparse
import gc
import json
from pathlib import Path
import shutil
import time

import h5py
import numpy as np

from .diffusion_aging_model import FrozenDiffusionAging, read_profile
from .ncr18650b import Source, extract as decode_source
from .ncr_diffusion_data import load as electrical_data
from .ncr_initial_characterization import characterize
from .repeat_access_data import schedule, load
from .state_aging_pair import extract
from .sources import save, digest

POLICY = Path('data/model-registry/splits/panasonic-ncr18650b-vvirtual-v1-v1.json')
RAW = Path('data/experiments/panasonic-ncr18650b-vvirtual-v1')
KNOWN = ('2_117', '2_079', '2_118', '2_081')
KNOWN_INPUTS = Path('data/development/ncr-repeat-access-inputs-20261120-r3')
KNOWN_INITIAL = Path('data/calibration/model-ncr-charge-diffusion-20261120-r5/conditional-parameters.json')


def eligible_cells(policy, root):
    return [r for r in policy['files'] if r['role'] != 'final_validation' and (root/r['path']).is_file()]


def observations(metadata):
    """Extract conditional cutoff boundaries, retaining individual refusals."""
    result, refused = [], []
    tests = {r['test']: r for r in metadata['tests']}
    with h5py.File(metadata['source']) as source:
        for index, ref in enumerate(metadata['references']):
            test = tests[ref['test']]
            group = source['tests'][f"test_{ref['test']:04}"]
            times, currents, voltages = [group[k][:].astype(float) for k in ('test_time', 'current', 'voltage')]
            for number, repeat in enumerate(test['capacity_repeats']):
                row = dict(reference=index, test=ref['test'], repeat=number,
                           capacity_ah=repeat['capacity_ah'], temperature_c=repeat['temperature_median_c'])
                try:
                    first, last = np.searchsorted(times, [repeat['start_s'], repeat['end_s']])
                    if times[first] != repeat['start_s'] or times[last] != repeat['end_s']:
                        raise ValueError('Exact discharge endpoint missing')
                    rest = first
                    while rest > 0 and abs(currents[rest-1]) < .01:
                        rest -= 1
                    if rest == first or times[first]-times[rest] < 1200:
                        raise ValueError('Missing preceding equilibrium-rest boundary')
                    current = float(np.median(currents[first:last+1]))
                    charge_error = -current*(times[last]-times[first])/3600-repeat['capacity_ah']
                    delta = float(np.max(abs(currents[first:last+1]-current)))
                    if delta > .05 or abs(charge_error) > .01:
                        raise ValueError(f'Constant-current approximation fails: delta={delta}, charge error={charge_error}')
                    row.update(current_a=current, initial_voltage_v=float(voltages[first-1]),
                               preceding_rest_s=float(times[first]-times[rest]),
                               cc_charge_error_ah=float(charge_error), max_current_delta_a=delta)
                    result.append(row)
                except ValueError as error:
                    refused.append(dict(row, reason=str(error)))
    return result, refused


def prepare_inputs(folder, metadata_path, bin_seconds=60., voltage_lower_v=0., voltage_upper_v=4.6):
    folder.mkdir(parents=True, exist_ok=False)
    metadata = json.loads(metadata_path.read_text())
    rows = schedule(metadata)
    extra = []
    for row in rows:
        extra.extend(row[k] for k in ('first_start_day', 'first_day', 'second_start_day', 'second_day'))
        extra.extend(np.arange(row['first_start_day'], row['second_day'], bin_seconds/86400))
    case = extract(metadata['protocol'], metadata['id'], metadata['split'], folder,
                   bin_days=bin_seconds/86400, voltage_bin=.003125,
                   include_prefix=True, include_discharge=True, voltage_moments=True,
                   extra_days=np.unique(extra), sparse=True, source_path=metadata_path,
                   voltage_lower_v=voltage_lower_v,voltage_upper_v=voltage_upper_v)
    save(folder/(metadata['id']+'-repeats.json'), dict(pairs=rows, source=str(metadata_path),
         source_sha256=digest(metadata_path), pair_grid_max_s=bin_seconds))
    del case
    return load(folder, metadata['id'])


def evaluate(model, case, initial, rows, *, subdivisions=1):
    state = model.history(case, initial_tau_s=initial['tau_s'],
                          initial_temperature_c=case['repeat_rows'][0]['first_temperature_c'],
                          subdivisions=subdivisions)
    predictions, refused = [], []
    for row in rows:
        index = row['reference']
        position = (case['first_positions'] if row['repeat'] == 0 else case['positions'])[index]
        try:
            value = model.discharge(state['persistent'][position], state['labile'][position],
                                    initial_tau_s=initial['tau_s'], initial_r_ohm=initial['r_ohm'],
                                    initial_temperature_c=case['repeat_rows'][0]['first_temperature_c'],
                                    temperature_c=row['temperature_c'], current_a=row['current_a'],
                                    initial_voltage_v=row['initial_voltage_v'])
            prediction = float(value['capacity_ah'])
            if not np.isfinite(prediction):
                raise ValueError('Nonfinite predicted capacity')
            predictions.append(dict(row, day=float(case['edges'][position]), predicted_capacity_ah=prediction,
                error_ah=prediction-row['capacity_ah'], event=str(value['event'].item()),
                parameters=value['parameters'].tolist(), persistent=float(state['persistent'][position]),
                labile=float(state['labile'][position])))
        except ValueError as error:
            refused.append(dict(row, reason=str(error)))
    ledger = dict(persistent_monotone=bool(np.all(np.diff(state['persistent']) >= 0)),
                  minimum_stock=float(min(state['labile'].min(), state['available'].min())),
                  stock_residual=float(np.max(abs(state['persistent']+state['labile']+state['available']-1))))
    return predictions, refused, ledger


def summary(rows):
    errors = np.array([r['error_ah'] for r in rows])
    return dict(points=len(rows), rmse_ah=float(np.sqrt(np.mean(errors**2))) if len(rows) else None,
                max_abs_ah=float(np.max(abs(errors))) if len(rows) else None,
                within_tolerance=int(np.count_nonzero(abs(errors) <= .1)),
                non_voltage_events=sum(r['event'] != 'voltage_cutoff' for r in rows))


def run(profile_path, output, cells=None, monitor=True, voltage_lower_v=0., voltage_upper_v=4.6):
    output.mkdir(parents=True, exist_ok=False)
    source = Source(RAW, POLICY)
    declared = eligible_cells(source.policy, RAW)
    if cells:
        unknown = set(cells)-{r['physical_cell'] for r in declared}
        if unknown:
            raise ValueError('Unavailable or sealed cells: '+str(sorted(unknown)))
        declared = [r for r in declared if r['physical_cell'] in cells]
    declared.sort(key=lambda r: (r['physical_cell'] not in KNOWN, r['physical_cell']))
    frozen, profile = read_profile(profile_path)
    shutil.copyfile(profile_path, output/'profile.json')
    code = output/'source'; code.mkdir()
    for name in ('ncr_frozen_campaign.py', 'ncr_initial_characterization.py', 'ncr_diffusion_data.py',
                 'ncr_diffusion_fit.py', 'ncr18650b.py', 'state_aging_pair.py', 'repeat_access_data.py',
                 'diffusion_aging_model.py', 'diffusion_aging_observation.py', 'charge_diffusion.py',
                 'maturation.py', 'maturation_kernel.cpp'):
        shutil.copyfile(Path(__file__).with_name(name), code/name)
    save(output/'plan.json', dict(profile=str(profile_path), profile_sha256=digest(profile_path),
         policy_sha256=digest(POLICY), source_manifest_sha256=digest(RAW/'source-manifest.json'),
         cells=declared, aging_fit=False, common_circuit_fit=False, final_opened=False,
         characterization='Only first reference first repeat Q/tau/R with frozen common circuit; only tau/R carried forward',
         numerical='60s input history; full tighter solver replay per cell. Input-grid transfer qualification separate.',
         histogram_voltage_bounds_v=[voltage_lower_v,voltage_upper_v],
         observed_history_only=True,
         boundaries=profile['boundaries'], scope='Transfer development screen; no native promotion'))
    status = dict(kind='calendar_capacity', model='panasonic-ncr18650b', run=output.name,
                  status='running', stage='Frozen r12 transfer screen', cases=[],
                  holdout='No aging refit; initial first-repeat characterization only; final cells sealed')
    save(output/'status.json', status)
    if monitor:
        live = Path('data/calibration/model-electrical-live/status.json'); pending = live.with_suffix('.new')
        pending.unlink(missing_ok=True); pending.symlink_to((output/'status.json').resolve()); pending.replace(live)
    model = FrozenDiffusionAging(frozen, output/'kernel')
    known = json.loads(KNOWN_INITIAL.read_text())
    completed, refused = [], []
    started = time.monotonic()
    for number, declared_cell in enumerate(declared):
        cell = declared_cell['physical_cell']; folder = output/cell; folder.mkdir()
        status.update(stage=f'{number+1}/{len(declared)} {cell}: verify source and initial boundary',
                      wall_s=time.monotonic()-started)
        save(output/'status.json', status)
        case = None
        try:
            metadata = decode_source(source, cell, observed_history_only=True)
            save(folder/'metadata.json', metadata)
            status['stage'] = f'{number+1}/{len(declared)} {metadata["protocol"]}/{cell}: initial characterization'
            save(output/'status.json', status)
            if cell in KNOWN:
                tau, resistance = np.exp(known[cell][0]['parameters'][1:3])
                initial = dict(tau_s=float(tau), r_ohm=float(resistance), reused_initial_only=str(KNOWN_INITIAL),
                               source_sha256=digest(KNOWN_INITIAL))
            else:
                first = electrical_data(cell, True, metadata_path=folder/'metadata.json', repeats=(0,))[0]
                initial = characterize(first, frozen['common'])
                del first
            save(folder/'initial.json', initial)
            rows, input_refusals = observations(metadata)
            save(folder/'observations.json', dict(rows=rows, refused=input_refusals))
            status['stage'] = f'{number+1}/{len(declared)} {metadata["protocol"]}/{cell}: prepare complete 60s load history'
            save(output/'status.json', status)
            case = load(KNOWN_INPUTS, cell) if cell in KNOWN else prepare_inputs(
                folder/'inputs', folder/'metadata.json', voltage_lower_v=voltage_lower_v,
                voltage_upper_v=voltage_upper_v)
            status['stage'] = f'{number+1}/{len(declared)} {metadata["protocol"]}/{cell}: integrate frozen law and cutoff'
            save(output/'status.json', status)
            predictions, model_refusals, ledger = evaluate(model, case, initial, rows)
            status['stage'] = f'{number+1}/{len(declared)} {metadata["protocol"]}/{cell}: tighter solver replay'
            save(output/'status.json', status)
            tighter, tighter_refusals, _ = evaluate(model, case, initial, rows, subdivisions=2)
            by_key = {(r['reference'], r['repeat']):r for r in tighter}
            numerical_error = max((abs(r['predicted_capacity_ah']-by_key[(r['reference'],r['repeat'])]['predicted_capacity_ah'])
                                  for r in predictions if (r['reference'],r['repeat']) in by_key), default=0.)
            result = dict(cell=cell, protocol=metadata['protocol'], condition=metadata['condition'],
                          source_role=declared_cell['role'], previous_r12_development=cell in KNOWN,
                          predictions=predictions, input_refusals=input_refusals, model_refusals=model_refusals,
                          tighter_refusals=tighter_refusals, ledger=ledger, solver_refinement_max_ah=numerical_error,
                          numerical_solver_passed=(not tighter_refusals and numerical_error<.001
                              and ledger['persistent_monotone'] and ledger['minimum_stock']>=0
                              and ledger['stock_residual']<1e-12),
                          second=summary([r for r in predictions if r['repeat']==1]),
                          later_first=summary([r for r in predictions if r['repeat']==0 and r['reference']>0]))
            save(folder/'report.json', result); completed.append(result)
            for repeat in (1,0):
                values = [r for r in predictions if r['repeat']==repeat]
                if not values:continue
                score = summary(values)
                status['cases'].append(dict(id=f'{metadata["protocol"]}/{cell}/repeat{repeat+1}',
                    split='prior r12 development' if cell in KNOWN else 'frozen transfer check',
                    days=[r['day'] for r in values], measured_capacity_ah=[r['capacity_ah'] for r in values],
                    predicted_capacity_ah=[r['predicted_capacity_ah'] for r in values],
                    rmse_fraction=score['rmse_ah']/values[0]['capacity_ah']))
            print(cell, metadata['protocol'], result['second'], flush=True)
        except (ValueError, KeyError, OSError) as error:
            rejection = dict(cell=cell, source_role=declared_cell['role'], reason=str(error),
                             stage=status['stage'], classification='input or model boundary refusal; not a successful prediction')
            save(folder/'refusal.json', rejection); refused.append(rejection)
            print('REFUSED', cell, str(error), flush=True)
        finally:
            del case
            model.simulator._forcing.clear()
            gc.collect()
        save(output/'report.json', completed); save(output/'refusals.json', refused)
        status.update(stage=f'Frozen r12: {number+1}/{len(declared)} processed; {len(completed)} evaluated, {len(refused)} refused',
                      wall_s=time.monotonic()-started)
        save(output/'status.json', status)
    groups = {}
    for row in completed:
        groups.setdefault(row['protocol'], []).extend(r for r in row['predictions'] if r['repeat']==1)
    aggregate = dict(requested_cells=len(declared), evaluated_cells=len(completed), refused_cells=len(refused),
                     final_opened=False, profile_unchanged=digest(profile_path)==digest(output/'profile.json'),
                     protocols={key:summary(rows) for key,rows in sorted(groups.items())},
                     second_all=summary([p for r in completed for p in r['predictions'] if p['repeat']==1]),
                     second_new=summary([p for r in completed if not r['previous_r12_development'] for p in r['predictions'] if p['repeat']==1]),
                     scope='Frozen development transfer screen; observed discharge temperature/initial voltage; no native validation')
    save(output/'summary.json', aggregate)
    status.update(status='complete; frozen transfer screen', wall_s=time.monotonic()-started)
    save(output/'status.json', status)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', type=Path); parser.add_argument('output', type=Path)
    parser.add_argument('--cells', nargs='+')
    parser.add_argument('--no-monitor',action='store_true')
    parser.add_argument('--voltage-lower-v',type=float,default=0.)
    parser.add_argument('--voltage-upper-v',type=float,default=4.6)
    args = parser.parse_args()
    run(args.profile, args.output, args.cells, not args.no_monitor, args.voltage_lower_v,args.voltage_upper_v)
