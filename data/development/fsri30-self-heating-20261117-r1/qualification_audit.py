"""Audit completed fresh runs without changing fit scores or trajectories."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
LIMITS = dict(thermal_residual_j=1e-3, chemical_residual_j=1e-3,
              mass_residual_kg=1e-9, oxygen_residual_kg=1e-9)

for name in sys.argv[1:]:
    folder = ROOT / name
    result = json.loads((folder / 'result.json').read_text())
    raw = folder / 'trajectory.jsonl'
    cache = json.loads((folder / 'analysis-cache.json').read_text())
    assert cache['stamp'] == [raw.stat().st_size, raw.stat().st_mtime_ns]
    rows = cache['rows']
    ledgers = {k: max(abs(r[k]) for r in rows) for k in LIMITS}
    minimum = min(r['minimum_regular_step_s'] for r in rows
                  if r.get('minimum_regular_step_s', 0) > 0)
    counters = {k: max(r.get(k, 0) for r in rows) for k in
                ['floor_bounded_retries', 'split_step_retries',
                 'mc_saturated_visits_last_window']}
    checks = dict(completed=result['status'] == 'completed candidate',
                  fresh=result['fresh_from_zero'],
                  complete_trajectory=rows[-1]['time_s'] == result['end_s'],
                  minimum_step=minimum >= .005 - 1e-12,
                  ledgers=all(ledgers[k] <= LIMITS[k] for k in LIMITS),
                  no_floor_retry=counters['floor_bounded_retries'] == 0,
                  no_saturated_visits=counters['mc_saturated_visits_last_window'] == 0)
    report = dict(scope='Native conservation and step constraints; not experimental validation',
                  checks=checks, accepted=all(checks.values()),
                  maximum_absolute_ledgers=ledgers, limits=LIMITS,
                  minimum_regular_step_s=minimum, maximum_counters=counters,
                  average_realtime_factor=result['time_s'] / result['wall_s'])
    boundary = folder / 'boundary-audit.json'
    if boundary.exists():
        b = json.loads(boundary.read_text())
        delta = b['pre_ISC_delta']
        bc = dict(heater_zero=b['maximum_heater_after_latch_W'] == 0,
                  chemical_heat=delta['R2_J'] > 0,
                  core_heating=delta['contents_C'] > 0,
                  increasing_R2=b['pre_ISC_R2_power_increase_W'] > 0,
                  no_short=delta['ISC_J'] == 0,
                  charge_unchanged=delta['charge_J'] == 0,
                  subsequent_burst=b['first_post_cut_shell400'] is not None)
        report['heater_off_checks'] = bc
        report['heater_off_accepted'] = all(bc.values())
        before = [r for r in rows if r['time_s'] >= b['cutoff']['heater']['cutoff_s']
                  and r['batteries']['B10']['internal_short_j'] < 1e-6]
        t = np.array([r['time_s'] for r in before])
        y = np.array([r['shells_c']['B10:case:+x'] for r in before])
        starts = np.unique(np.r_[t, t - 10])
        starts = starts[(starts >= t[0]) & (starts + 10 <= t[-1])]
        drops = np.interp(starts, t, y) - np.interp(starts + 10, t, y)
        i = int(np.argmax(drops))
        report['heater_off_shell_cooling'] = dict(
            maximum_sampled_10s_drop_K=float(drops[i]), start_s=float(starts[i]),
            minimum_before_ISC_C=float(y.min()),
            note='Changed heater boundary only; no shell temperature clamp. Linear interpolation of native samples.')
    (folder / 'qualification-audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(name, json.dumps(report))
