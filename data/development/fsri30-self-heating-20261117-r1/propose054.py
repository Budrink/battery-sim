"""Single-factor residual-temperature diagnostic; unchanged finite inventories."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
seed=ROOT/'trial-052-thermal-throughput'; target=ROOT/'trial-054-retained-heat-transfer'
assert not target.exists()
c=json.loads((seed/'contract.json').read_text())
law=c['battery_models'][0]['shell']['contents_connectivity_per_m2']
assert law['destroyed_background_conductance_w_per_k']==38.4
law['destroyed_background_conductance_w_per_k']=90.
proposal=dict(seed=seed.name,calibrated=False,scope=__doc__,
 changes={'spent_contents_shell_contact_W_m2_K':[38.4,90.]},
 rationale='052 at2200 B17 core1151C/shell601C; +x contactG.03397W/K supplies18.74W while gas removes21.93W. '
 'For residual shell near735C, frozen gas334.8C and effective filmG.082W/K imply about33W output, '
 'requiring contactG~.079W/K at the observed core temperature. Contact90 gives .0796W/K before series correction. '
 'This is a fixed-state estimate only; native coupled dynamics must assess first tail and second timing.',
 residual_targets={'T5_mean2180_2220_C':769.615,'T4_mean2180_2220_C':734.763,'operational_tolerance_C':30},
 unchanged=['052 R1/R2/ISC and all finite inventories','heater and gas paths/films','intact contact law','native core and minimum step'],
 risks=['First-event tail may overheat; reject that rather than accept only the second residual.',
 '052 broad second front remains unresolved; this isolates the energy-transfer deficiency.',
 'No acceptance or promotion without full experimental and heater-off boundary checks.'])
c['name']='FSRI30 candidate054: transfer retained core heat after contact destruction'
c['metadata']['selfheat_trial054']=proposal
target.mkdir()
for name,value in [('contract.json',c),('proposal.json',proposal)]:
 (target/name).write_text(json.dumps(value,indent=2)+'\n')
prev=json.loads((seed/'result.json').read_text())
result=dict(status='prepared',calibrated=False,fresh_from_zero=True,end_s=2220,seed_trial=seed.name,
 probe_executable=prev['probe_executable'],probe_sha256=prev['probe_sha256'],
 stage='Fresh residual-temperature diagnostic; unchanged finite energy and self-heating',
 reason='Seed052, explicit return from rejected053 chemistry: only spent core-shell contact38.4->90. '
 'Targets include both residual shell means2180-2220; no added heat, no changed gas films. Candidate, not validation.')
(target/'result.json').write_text(json.dumps(result,indent=2)+'\n')
print(target)
