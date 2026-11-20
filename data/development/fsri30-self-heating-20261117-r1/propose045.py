"""Finite ISC stock / reciprocal gas-film candidate requested by the user."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parent
seed = ROOT / 'trial-043-gas-energy-partition'
target = ROOT / 'trial-045-short-stock-gas-film'
assert not target.exists(), 'Never overwrite a previous candidate'
contract = json.loads((seed / 'contract.json').read_text())
conversion = contract['battery_models'][0]['contents']['conversion']
rows = json.loads((seed / 'analysis-cache.json').read_text())['rows']
rows = [r for r in rows if r['batteries']['B10']['internal_short_j'] == 0]
t = np.array([r['time_s'] for r in rows])
temperature = np.array([r['batteries']['B10']['c'] + 273.15 for r in rows])
rate = conversion['degradation_rate_per_s'] * np.exp(
    conversion['degradation_activation_j_per_mol'] / 8.31446261815324 *
    (1 / conversion['degradation_reference_k'] - 1 / temperature))
access = conversion['degradation_access_time_s']
def integrated_rate(multiplier):
    return float(np.trapz(rate * multiplier / (1 + access * rate * multiplier), t))

short = conversion['internal_short']
old_gate, new_gate = short['onset_degradation'], .50
target_ratio = np.log1p(-new_gate) / np.log1p(-old_gate)
multiplier = brentq(lambda m: integrated_rate(m) / integrated_rate(1) - target_ratio, 1, 4)
old_rate = conversion['degradation_rate_per_s']
conversion['degradation_rate_per_s'] *= multiplier
short['full_degradation'] += new_gate - old_gate
short['onset_degradation'] = new_gate

changed = 0
for contact in contract['assembly']['gas_network']['thermal_contacts']:
    if not re.match(r'^B\d{2}:case:', contact.get('port_id', '')):
        continue
    exchange = contact['heat_exchange']
    exchange['h_w_per_m2_k'] *= .8
    exchange['c4_w_per_m2_k4'] *= .8
    changed += 1
assert changed > 0

proposal = dict(
    seed=seed.name, calibrated=False,
    nominal_fast_charge_J_before=conversion['full_charge_energy_j'] * old_gate,
    nominal_fast_charge_J_after=conversion['full_charge_energy_j'] * new_gate,
    total_charge_J=conversion['full_charge_energy_j'],
    gate_before=old_gate, gate_after=new_gate,
    gas_shell_film_factor=.8, changed_battery_thermal_contacts=changed,
    R1_reference_rate_before=old_rate,
    R1_reference_rate_after=conversion['degradation_rate_per_s'],
    R1_multiplier=multiplier,
    timing_estimate=dict(last_pre_ISC_sample_s=float(t[-1]),
        baseline_integrated_rate=integrated_rate(1),
        candidate_integrated_rate=integrated_rate(multiplier),
        scope='Frozen B10 mean-temperature history, not a coupled timing prediction. '
              'Matches relative integrated R1 exposure for the larger gate. '
              'Does not account for changed R2, shell or gas feedback.'),
    unchanged=['finite total electrical, chemical and volatile stocks',
        'R2 law, R1 activation and access time, short time and seed',
        'volatile phase from043 (not stopped044)',
        'solid contacts, fixture gas paths, enclosure films',
        'minstep, numerical controls, exposure .0005'],
    interpretation='Larger accessible ISC pulse by existing degradation gate; '
        'symmetric gas exchange reduced for every battery shell. No new source or loss.')
contract['name'] = 'FSRI30 candidate045: larger accessible short pulse, weaker gas films'
contract['metadata']['selfheat_trial045'] = proposal
target.mkdir()
for name, data in [('contract.json', contract), ('proposal.json', proposal)]:
    (target / name).write_text(json.dumps(data, indent=2) + '\n')
old = json.loads((seed / 'result.json').read_text())
meta = dict(status='prepared', calibrated=False, fresh_from_zero=True,
    end_s=2220, seed_trial=seed.name, probe_executable=old['probe_executable'],
    probe_sha256=old['probe_sha256'],
    stage='Fresh first-two-event calibration; accessible short stock / gas films',
    reason='User hypothesis: ISC gate .445 -> .50, finite total charge unchanged; '
           'all battery gas films x.8 in both directions. R1 reference rate x'
           f'{multiplier:.6f} from frozen-history clock estimate; full feedback unqualified. '
           'Seed043, original volatile rate, same qualified core and numerical constraints.')
(target / 'result.json').write_text(json.dumps(meta, indent=2) + '\n')
isolated = (seed / 'isolated.cpp').read_text().replace(
    '55000.,.54,240.', f'55000.,{.54 * multiplier:.17g},240.')
assert isolated != (seed / 'isolated.cpp').read_text()
(target / 'isolated.cpp').write_text(isolated)
print(json.dumps(proposal, indent=2))
