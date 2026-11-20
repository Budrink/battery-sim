"""Paired fresh heater-off boundary for050; not an experimental fit after cutoff."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
seed=ROOT/'trial-050-spent-contact';target=ROOT/'trial-051-cut165-boundary'
assert not target.exists()
c=json.loads((seed/'contract.json').read_text());h=c['conditions']['heating_protocols'][0];before=dict(h);h['cutoff_temperature_k']=438.15;h['cutoff_rate_k_per_s']=0.
proposal=dict(seed=seed.name,calibrated=False,scope=__doc__,before_heater=before,after_heater=dict(h),unchanged='All materials, geometry, initial states, R1/R2/ISC, finite inventories and numerical core.',checks=['latched heater power exactly zero','R2 increases temperature before ISC while electrical charge unchanged','subsequent burst with no external heater','mass/oxygen/chemical/thermal closure and minimum step .005','report shell cooling before ISC without temperature clamp'])
c['name']='FSRI30 boundary051: heater off165C, paired with050';c['metadata']['selfheat_boundary051']=proposal;target.mkdir()
for name,v in [('contract.json',c),('proposal.json',proposal)]: (target/name).write_text(json.dumps(v,indent=2)+'\n')
previous=json.loads((seed/'result.json').read_text());result=dict(status='prepared',calibrated=False,fresh_from_zero=True,end_s=1900,seed_trial=seed.name,probe_executable=previous['probe_executable'],probe_sha256=previous['probe_sha256'],stage='Fresh heater-off165C boundary; not an experimental fit after cutoff',reason='Paired050, only heater latch changed to165C. Verify autonomous R2 before ISC and finite balances; no data fit after boundary change.')
(target/'result.json').write_text(json.dumps(result,indent=2)+'\n')
print('Prepared only:',target)
