"""Frozen-coefficient later-week check, using only earlier measured resistance.

No fit or thermal parameter update. This separates a short first-cycle fit
from repeated operation and provides an explicit domain check before aging.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .thermal_calibrate import read_columns
from .thermal_network import ThermalNetwork
from .thermal_series import cell_prefix, digest, select_window, scores
from .thermal_status import case, publish


def check(source, output, days, hours=6.):
    output.mkdir(parents=True, exist_ok=False)
    original = json.loads((source / 'policy.json').read_text())
    frozen = json.loads((source / 'frozen-candidate.json').read_text())
    frozen.update(status='frozen later-week thermal check; no fit', continued_from=str(source),
                  continued_from_sha256=digest(source / 'frozen-candidate.json'))
    (output / 'frozen-candidate.json').write_text(json.dumps(frozen, indent=2) + '\n')
    mesh = json.loads((Path(frozen['qualification']) / 'base-cuda.json').read_text())
    series = json.loads(Path('data/calibration/hg2-series-002/series.json').read_text())
    catalog = {c['cell_id']: c for c in series['cases']}
    if any(digest(Path(p)) != sha for p, sha in original['pool_sources'].items()):
        raise ValueError('Measured bath source changed since thermal fit')
    pool_data = {p: read_columns(Path(p), ['timestamp', 't_pool_meas_degC'])[0] for p in original['pool_sources']}
    cases, results, displayed = [], {}, []
    publish(output, status='running', stage='Frozen physical parameters: later-week check, no refitting', cases=[],
            assessment='Same nine cells, measured bath/current and previously observed OT resistance.')
    for old in original['cases']:
        cid, target = old['id'], old['bath_target_c']
        path = next(Path(p) for p in old['inputs'] if 'cell_log_age_' in p)
        pulses_path = next(Path(p) for p in old['inputs'] if p.endswith('pulses.csv'))
        if any(digest(Path(p)) != sha for p, sha in old['inputs'].items()):
            raise ValueError('Source changed since initial calibration')
        data, quality = cell_prefix(path)
        cfg = catalog[cid]['configuration']
        window, bath = select_window(data, pool_data[old['pool_path']], target,
                                     float(cfg['I_chg_max_cyc_A']), abs(float(cfg['I_dischg_max_cyc_A'])),
                                     duration=hours * 3600.,
                                     not_before=old['absolute_start_timestamp_s'] + days * 86400.)
        with pulses_path.open() as stream:
            pulses = [r for r in csv.DictReader(stream) if float(r['at_room_temperature']) == 0
                      and float(r['after_charge']) == 0 and abs(float(r['temperature_c']) - target) < 2
                      and float(r['timestamp_s']) <= window[0, 0]]
        pulse = max(pulses, key=lambda r: float(r['timestamp_s']))
        metadata = dict(old, split='later_week_check', original_split=old['split'],
                        absolute_start_timestamp_s=float(window[0, 0]), source_quality=quality,
                        resistance_source=pulse, resistance_ohm=float(pulse['resistance_10ms_ohm']))
        c = dict(metadata, time_s=window[:, 0]-window[0, 0], current_a=window[:, 1],
                 bath_k=bath, measured_k=window[:, 2]+273.15)
        np.savez_compressed(output / (cid+'-input.npz'), **{k: c[k] for k in ('time_s', 'current_a', 'bath_k', 'measured_k')})
        n = ThermalNetwork(mesh, bath_scale=frozen['bath_h_w_per_m2_k'][str(target)]/100.)
        p = n.replay(c['time_s'], c['current_a'], c['bath_k'], c['resistance_ohm'], c['measured_k'][0])
        np.savez_compressed(output / (cid+'-trajectory.npz'), predicted_k=p)
        results[cid] = dict(split='later_week_check', scores=scores(n, p, c))
        cases.append(metadata)
        displayed.append(case(n, c['time_s'], p, c['current_a'], c['bath_k'], cid,
                              f'Later-week check, {target} C; h/material frozen, earlier measured R; no aging fit', c['measured_k']))
        publish(output, status='running', stage='Frozen coefficients, later-week physical replay', cases=displayed,
                assessment=f'{len(cases)}/{len(original["cases"])} cells checked; no temperature/time shifts or parameter refitting.')
    policy = dict(original, cases=cases, continued_from=str(source), later_window_min_days=days,
                  window_hours=hours,
                  fit='None; first hour conditioned initialization excluded from scoring',
                  resistance_policy='Latest same-branch OT pulse BEFORE each window, independent measured input; not predicted aging resistance')
    (output / 'policy.json').write_text(json.dumps(policy, indent=2)+'\n')
    rmse = float(np.sqrt(np.mean([v['scores']['all_scored']['rmse_k']**2 for v in results.values()])))
    report = dict(status='completed frozen later-week check', calibration_complete=False,
                  cases=results, aggregate_rmse_k=dict(later_week_check=rmse),
                  thermal_screen_passed=all(v['scores']['all_scored']['rmse_k'] <= .5 and
                                           v['scores']['all_scored']['max_abs_k'] <= 1.5 for v in results.values()),
                  scope='Conditioned thermal windows; does not validate lifetime aging or resistance evolution')
    (output / 'report.json').write_text(json.dumps(report, indent=2)+'\n')
    publish(output, status='frozen later-week check complete', stage='Repeated cycling: same physical cylinder, no refitting',
            cases=displayed, assessment=f'{len(cases)} later-week windows: RMSE {rmse:.3f} K. No chemistry promotion; thermal candidate remains conditional.')
    print(json.dumps(dict(rmse_k=rmse, cases=len(cases)), indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--days', type=float, default=7.)
    p.add_argument('--hours', type=float, default=6.)
    a = p.parse_args()
    if a.hours < 6 or a.days < 0:
        p.error('Need at least six hours and a nonnegative later-window offset')
    check(a.source, a.output, a.days, a.hours)
