"""Fresh046: apparatus warmup and temperature sensitivity of finite R2."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
seed = ROOT / 'trial-045-short-stock-gas-film'
target = ROOT / 'trial-046-heater-sharp-r2'
assert not target.exists(), 'Preserve all previous candidates'
heater_fit = json.loads((ROOT / 'heater-proposal046.json').read_text())
c = json.loads((seed / 'contract.json').read_text())
heater = c['conditions']['heating_protocols'][0]
old_heater = dict(heater)
heater['initial_temperature_k'] = heater_fit['heater_initial_temperature_K']
heater['proportional_w_per_k'] = heater_fit['heater_gain_W_K']
law = c['battery_models'][0]['contents']['conversion']
old_ea = law['reaction_activation_j_per_mol']
old_rate = law['reaction_rate_per_s']
new_ea, pivot_k, pivot_factor = 75000., 438.15, .85
law['reaction_rate_per_s'] *= pivot_factor * math.exp(
    (old_ea - new_ea) / 8.31446261815324 * (1 / law['reaction_reference_k'] - 1 / pivot_k))
law['reaction_activation_j_per_mol'] = new_ea
proposal = dict(seed=seed.name, calibrated=False,
    heater_before=old_heater, heater_after=dict(heater),
    apparatus_note='Initial controller setpoint is not initial material temperature. '
      'Below-ambient ramp setpoint delays heater energization; heater cannot cool. '
      'All bodies start at the original ambient. Physical data time remains unchanged. '
      'This apparatus setting is inferred from warmup, not confirmed experimentally.',
    heater_surrogate=heater_fit,
    R2_before=dict(activation_J_mol=old_ea,reference_rate_per_s=old_rate),
    R2_after=dict(activation_J_mol=new_ea,reference_rate_per_s=law['reaction_rate_per_s']),
    R2_rate_ratios={str(t):pivot_factor*math.exp((new_ea-old_ea)/8.31446261815324 *
                       (1/pivot_k-1/(t+273.15))) for t in [100,140,165,180,200,250,400]},
    rationale='045 warmup too hot; B10 front 37.9s early. Secondary R2 thermal '
      'front precedes ISC and broadens the shell rise. Suppress lower-temperature '
      'R2 while steepening its hot response; same finite energy inventories.',
    unchanged=['all finite mass, electrical, chemical stocks',
      'R1 law, gate .50, discharge time .05, seed',
      'gas films at .8, solid contacts, volatile phase',
      'gas geometry, numerical accuracy, minimum step .005'])
c['name'] = 'FSRI30 candidate046: corrected heater warmup, steeper finite R2'
c['metadata']['selfheat_trial046'] = proposal
target.mkdir()
for name,data in [('contract.json',c),('proposal.json',proposal)]:
    (target/name).write_text(json.dumps(data,indent=2)+'\n')
previous=json.loads((seed/'result.json').read_text())
result=dict(status='prepared',calibrated=False,fresh_from_zero=True,end_s=2220,
    seed_trial=seed.name,probe_executable=previous['probe_executable'],
    probe_sha256=previous['probe_sha256'],
    stage='Fresh calibration; inferred heater warmup and steeper finite R2',
    reason='Seed045; fixed .1K/s heater ramp with inferred setpoint/gain from cold '
      'warmup, no data time shift. R2 Ea55->75kJ/mol, rate at165C x.85. '
      'Finite energy, R1, .50 ISC gate, .8 gas films and numerical constraints unchanged. '
      'Apparatus setting inferred, not measured; candidate, not validation.')
(target/'result.json').write_text(json.dumps(result,indent=2)+'\n')
source=(seed/'isolated.cpp').read_text()
source=source.replace('3.6987744542974965e-05,55000.',
    f'{law["reaction_rate_per_s"]:.17g},75000.')
assert source!=(seed/'isolated.cpp').read_text()
(target/'isolated.cpp').write_text(source)
print(json.dumps(proposal,indent=2))
