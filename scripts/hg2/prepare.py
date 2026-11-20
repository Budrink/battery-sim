"""Prepare first HG2 series, with whole-cell and whole-condition holdouts.
Run: python3 -m scripts.hg2.prepare --output data/calibration/hg2-series-001
Never fits or promotes a material profile. No FSRI chemistry/geometry is copied.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import zipfile
from .dataset import (configurations, rows, split, capacity_observation, pulse_observation,
                      CUTOFF_UNIX_S, PARAMETERS, CONDITION_HOLDOUT, NOMINAL_CAPACITY_AH)
from .fetch import digest


def write_csv(path, records):
    if not records:
        raise ValueError(f'No usable observations: {path}')
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def prepare(root, output, parameters=PARAMETERS, condition_holdout=CONDITION_HOLDOUT, allow_incomplete=False):
    if not set(condition_holdout).issubset(parameters):
        raise ValueError('Holdout conditions must be included in the selected parameters')
    source = json.loads((root / 'source-manifest.json').read_text())
    for file in source['files']:
        if digest(root / file['path']) != file['sha256']:
            raise ValueError(f'Source checksum mismatch: {file["path"]}')
    # Refuse to overwrite a previous prepared series/results.
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(format_version=1, status='prepared_not_calibrated', cell_model='LG INR18650HG2',
                    source_doi=source['source_doi'], source_manifest=str(root / 'source-manifest.json'),
                    source_manifest_sha256=digest(root / 'source-manifest.json'),
                    nominal_capacity_ah=NOMINAL_CAPACITY_AH,
                    cutoff_exclusive_unix_s=CUTOFF_UNIX_S, parameter_ids=parameters,
                    condition_holdout_ids=condition_holdout, cases=[], excluded_cases=[])
    quality = {}
    raw = root / 'raw'
    with zipfile.ZipFile(raw / 'cell_eocv2.zip') as eoc, zipfile.ZipFile(raw / 'cell_plsv2.zip') as pls:
        for cell_id, cfg, cfg_member in configurations(raw, parameters):
            role = split(int(cfg['parameter_id']), int(cfg['parameter_nr']), condition_holdout)
            case_dir = output / cell_id
            case_dir.mkdir()
            case = dict(cell_id=cell_id, split=role, configuration=cfg, cfg_member=cfg_member)
            quality[cell_id] = {}
            for archive, prefix, filter_row, filename in (
                (eoc, 'cell_eocv2_', capacity_observation, 'capacity.csv'),
                (pls, 'cell_plsv2_', pulse_observation, 'pulses.csv')):
                member = prefix + cell_id + '.csv'
                records = []
                reasons = Counter()
                for number, row in enumerate(rows(archive, member), 2):
                    observation, reason = filter_row(row)
                    if reason:
                        reasons[reason] += 1
                    else:
                        records.append(dict(source_csv_row=number, **observation))
                if any(b['timestamp_s'] <= a['timestamp_s'] for a, b in zip(records, records[1:])):
                    raise ValueError(f'Non-increasing timestamps: {member}')
                quality[cell_id][filename] = dict(accepted=len(records), excluded=dict(reasons))
                if len(records) < (2 if filename == 'capacity.csv' else 1):
                    reason=f'Insufficient usable {filename}: {len(records)}'
                    if not allow_incomplete:raise ValueError(f'{cell_id}: {reason}; see raw source, do not impute')
                    manifest['excluded_cases'].append(dict(cell_id=cell_id,reason=reason,
                        source_member=member,source_member_sha256=hashlib.sha256(archive.read(member)).hexdigest(),
                        quality=quality[cell_id]))
                    case['excluded']=True
                    break
                if filename == 'capacity.csv':
                    if any(b['positive_charge_ah'] < a['positive_charge_ah'] for a, b in zip(records, records[1:])):
                        raise ValueError(f'Non-monotone accumulated charge: {member}')
                    case['initial_capacity_ah'] = records[0]['capacity_ah']
                    case['initial_timestamp_s'] = records[0]['timestamp_s']
                    case['initial_positive_charge_ah'] = records[0]['positive_charge_ah']
                write_csv(case_dir / filename, records)
                case[filename.removesuffix('.csv')] = dict(path=str(Path(cell_id) / filename),
                    rows=len(records), source_archive=str(raw / Path(archive.filename).name), member=member,
                    member_sha256=hashlib.sha256(archive.read(member)).hexdigest(),
                    output_sha256=digest(case_dir / filename))
                quality[cell_id][filename] = dict(accepted=len(records), excluded=dict(reasons))
            if not case.get('excluded'):manifest['cases'].append(case)
    expected = len(parameters) * 3
    if len(manifest['cases']) + len(manifest['excluded_cases']) != expected:
        raise ValueError(f'Expected {expected} selected cells, found {len(manifest["cases"])}')
    manifest['counts_by_split'] = dict(Counter(c['split'] for c in manifest['cases']))
    manifest['stages'] = [
        dict(id='01-fresh-resistance', input='pulses.csv',
             selection='first RT 50% SOC pulse per cell',
             parameters=['electrical.resistance_ohm'],
             targets=['resistance_10ms_ohm'],
             notes='1s resistance is a polarization diagnostic, not interchangeable with instantaneous I2R.'),
        dict(id='02-calendar-control', input='capacity.csv',
             selection='P010/P011/P014/P015 fit cells; include CU positive throughput',
             parameters=['conditional calendar-loss rate by temperature and storage SOC'],
             targets=['capacity_ah'],
             notes='Calendar controls undergo charge during checkups; never assume Q+=0.'),
        dict(id='03-charge-aging', input='capacity.csv',
             selection='cycling fit cells; positive cumulative charge / original 3 Ah',
             parameters=['conversion.charge_degradation_per_nominal_charge'],
             targets=['capacity_ah'],
             notes='Capacity retention is an explicit observation proxy, not measured R1 or runaway propensity.'),
        dict(id='04-resistance-aging', input='pulses.csv',
             selection='same SOC/temperature/direction; join preceding capacity checkup explicitly',
             parameters=['electrical.product_conductivity_ratio'],
             targets=['resistance_10ms_ohm'],
             notes='Conditional identification only; compare 1s polarization separately.'),
        dict(id='05-holdout', selection='all holdout_cell and holdout_condition data',
             parameters=[], notes='Freeze fitted values before evaluating. No random row splits.')]
    (output / 'series.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (output / 'quality.json').write_text(json.dumps(quality, indent=2) + '\n')
    print(json.dumps(dict(cells=len(manifest['cases']), split=manifest['counts_by_split'],
                         capacity_observations=sum(c['capacity']['rows'] for c in manifest['cases']),
                         pulse_observations=sum(c['pulses']['rows'] for c in manifest['cases'])), indent=2))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/experiments/hg2-kit-v2'))
    parser.add_argument('--output', type=Path, default=Path('data/calibration/hg2-series-001'))
    parser.add_argument('--parameters', type=int, nargs='+', default=PARAMETERS)
    parser.add_argument('--condition-holdout', type=int, nargs='+', default=CONDITION_HOLDOUT)
    parser.add_argument('--allow-incomplete',action='store_true',help='Record and exclude cells lacking usable observations; never impute')
    args = parser.parse_args()
    prepare(args.root, args.output, args.parameters, args.condition_holdout, args.allow_incomplete)
