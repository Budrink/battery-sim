"""Evaluate the predeclared gas-exposure sensitivity limits after both runs finish."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REF = ROOT / 'trial-031-short-conductive-pulse'
FINE = ROOT / 'trial-037-selected031-gas-quarter-ms'
policy = json.loads((FINE / 'numerical-replay-policy.json').read_text())
reports = [json.loads((p / 'first-two-report.json').read_text()) for p in (REF, FINE)]
audits = [json.loads((p / 'qualification-audit.json').read_text()) for p in (REF, FINE)]
assert all(a['accepted'] for a in audits), 'Incomplete run or conservation/step failure'
assert all(hashlib.sha256((p / 'contract.json').read_bytes()).hexdigest()
           == policy['contract_sha256'] for p in (REF, FINE))
comparisons = {}

def compare(key, a, b, category):
    limit = policy['maximum_absolute_differences'][category]
    comparisons[key] = dict(reference=a, finer=b, difference=b-a, limit=limit,
                            passes=abs(b-a) <= limit)

a, b = reports
for cell, index in [('B10', 0), ('B17', 1)]:
    am, bm = a['measured'][cell], b['measured'][cell]
    front = 'front400_first_s' if index == 0 else 'front400_second_s'
    compare(cell + '_front400_s', am[front], bm[front], 'main_front400_s')
    ap, bp = am['peaks'][index], bm['peaks'][index]
    compare(cell + '_peak_time_s', ap['time_s'], bp['time_s'], 'peak_time_s')
    compare(cell + '_peak_C', ap['temperature_C'], bp['temperature_C'], 'peak_temperature_C')
    mean = 'mean1950_2100_C' if index == 0 else 'mean1900_2100_C'
    compare(cell + '_mean_C', am[mean], bm[mean], 'mean_temperature_C')
for key, category in [('B10_preburst_mean_error_C', 'preheat_mean_error_C'),
                      ('first_vent_shell_C', 'first_vent_shell_C')]:
    compare(key, a['checks'][key]['value'], b['checks'][key]['value'], category)
for key, category in [('time_s', 'peak_time_s'), ('temperature_C', 'peak_temperature_C')]:
    compare('B10_second_peak_' + key, a['measured']['B10']['peaks'][1][key],
            b['measured']['B10']['peaks'][1][key], category)
result = dict(scope=policy['scope'], accepted=all(c['passes'] for c in comparisons.values()),
              contract_identical=True, standard_exposure_s=.0005, finer_exposure_s=.00025,
              comparisons=comparisons, native_constraints=audits,
              independent_validation=False, default_runtime_changed=False)
(FINE / 'numerical-comparison.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
