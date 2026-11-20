"""Measured fresh HG2 resistance surface, separate from thermal/aging fits.

Use first OT after-discharge pulse at each SOC. R10ms and R1s are distinct
observables; R1s is not silently added to Joule heat. No extrapolation beyond
the measured 10..90% SOC / 25..40 C domain, no native SOC-law promotion.
"""
import argparse
import csv
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from .thermal_series import digest

SOC = (10, 30, 50, 70, 90)


def calibrate(thermal, archive_path, output):
    output.mkdir(parents=True, exist_ok=False)
    policy = json.loads((thermal / 'policy.json').read_text())
    observations = []
    with zipfile.ZipFile(archive_path) as archive:
        for c in policy['cases']:
            member = 'cell_plsv2_' + c['id'] + '.csv'
            with archive.open(member) as stream:
                rows = [r for r in csv.DictReader(io.TextIOWrapper(stream), delimiter=';')
                        if r['seq_nr'] == '0' and r['is_rt'] == '0' and r['cyc_charged'] == '0'
                        and float(r['soc_nom']) in SOC and abs(float(r['t_avg_degC']) - c['bath_target_c']) < 2]
            selected = [min((r for r in rows if float(r['soc_nom']) == soc), key=lambda r: float(r['timestamp_s'])) for soc in SOC]
            timestamps = [float(r['timestamp_s']) for r in selected]
            if max(timestamps) - min(timestamps) > 86400:
                raise ValueError('Fresh SOC sweep spans different check-ups: ' + c['id'])
            for row in selected:
                r10, r1 = float(row['r_ref_10ms_mOhm'])*.001, float(row['r_ref_1s_mOhm'])*.001
                if not np.isfinite([r10, r1]).all() or min(r10, r1) <= 0:
                    raise ValueError('Invalid measured pulse resistance')
                observations.append(dict(cell_id=c['id'], split=c['split'], temperature_group_c=c['bath_target_c'],
                                         measured_temperature_c=float(row['t_avg_degC']), soc_percent=float(row['soc_nom']),
                                         timestamp_s=float(row['timestamp_s']), source_member=member,
                                         resistance_10ms_ohm=r10, resistance_1s_ohm=r1))
    (output / 'observations.json').write_text(json.dumps(observations, indent=2)+'\n')
    grids = {}
    for kind in ('resistance_10ms_ohm', 'resistance_1s_ohm'):
        grids[kind] = {str(temp): [float(np.exp(np.mean([np.log(r[kind]) for r in observations
                      if r['split'] == 'fit' and r['temperature_group_c'] == temp and r['soc_percent'] == soc])))
                      for soc in SOC] for temp in (25, 40)}
    frozen = dict(status='measured electrical candidate; native SOC-dependent law not installed',
                  model='LG INR18650HG2', temperature_c=[25, 40], soc_percent=SOC, grids=grids,
                  interpolation='log-linear only inside measured temperature/SOC domain',
                  protocol='first OT after-discharge pulses; each waveform counted once',
                  heat_interpretation='10ms is ohmic proxy; 1s includes polarization, not an extra independent heat source',
                  source_archive=str(archive_path), source_sha256=digest(archive_path),
                  thermal_series=str(thermal), thermal_policy_sha256=digest(thermal/'policy.json'),
                  limits='No entropy identification, no below-10% SOC evidence, no aging fit or native SOC-law qualification')
    (output / 'frozen-candidate.json').write_text(json.dumps(frozen, indent=2)+'\n')
    scores = {}
    for split in sorted(set(r['split'] for r in observations)):
        scores[split] = {}
        for kind in grids:
            errors, relative = [], []
            for r in observations:
                if r['split'] != split:
                    continue
                predicted = grids[kind][str(r['temperature_group_c'])][SOC.index(r['soc_percent'])]
                errors.append(predicted-r[kind]); relative.append((predicted/r[kind]-1)*100)
            scores[split][kind] = dict(rmse_mohm=float(1000*np.sqrt(np.mean(np.array(errors)**2))),
                                      relative_rmse_percent=float(np.sqrt(np.mean(np.array(relative)**2))),
                                      max_relative_percent=float(np.max(abs(np.array(relative)))), n=len(errors))
    report = dict(status='completed measured electrical characterization', scores=scores,
                  calibration_complete=False, native_law_installed=False,
                  next='Qualify a genuine charge-state/ohmic/polarization model before applying this SOC map to native dynamics')
    (output / 'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(scores, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('thermal', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--archive', type=Path, default=Path('data/experiments/hg2-kit-v2/raw/cell_plsv2.zip'))
    a = p.parse_args()
    calibrate(a.thermal, a.archive, a.output)
