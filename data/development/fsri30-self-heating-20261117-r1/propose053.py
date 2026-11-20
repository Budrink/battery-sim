"""Finite-energy repartition: limit chemical shoulder, strengthen electrical pulse.

This is a material-law candidate, not a numerical fix or an accepted fit.
All charge, chemical and volatile inventories and thermal/gas geometry remain.
"""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
seed=ROOT/'trial-052-thermal-throughput'; target=ROOT/'trial-053-pulse-partition'
assert not target.exists()
c=json.loads((seed/'contract.json').read_text())
law=c['battery_models'][0]['contents']['conversion']
before=json.loads(json.dumps(law))
law['degradation_rate_per_s']*=1.6
law['degradation_access_time_s']=120.
law['reaction_rate_per_s']*=1.3
law['gas_chemical_fraction']=.65
law['internal_short']['onset_degradation']=.7
law['internal_short']['full_degradation']=.7005
proposal=dict(scope=__doc__,seed=seed.name,calibrated=False,
    changes={k:dict(before=before[k],after=law[k]) for k in law if before[k]!=law[k]},
    rationale='052 B17 releases14.21kJ local R2 before ISC and has a42s shell shoulder. '
      'Halve the local share of the SAME R2 energy, retain the other half as explicit gas chemical stock. '
      'Raise accessible electrical fraction .50->.70, moving8.2944kJ from protected tail into the pulse. '
      'Access120 with R1x1.6 follows the conditional short-clock proposal; R2x1.3 compensates '
      'part of the lower local fraction without preserving the excessive complete chemical impulse.',
    conditional_clock_evidence='clock-alignment053-access.json: R1x1.6,R2x.65,access120,gate.70 '
      'gave B10 hot+1s/gate-3.5s and B17 gate-14.75s. New local R2 power at fixed precursor '
      'equals that proposal (1.3*.35=.65*.70), but faster precursor depletion changes the '
      'coupled trajectory. Those times are NOT predictions or qualification for053.',
    energy_estimate=dict(full_charge_J=law['full_charge_energy_j'],
      nominal_fast_electrical_before_J=.5*law['full_charge_energy_j'],
      nominal_fast_electrical_after_J=.7*law['full_charge_energy_j'],
      B17_same_reacted_mass_preISC_local_R2_before_J=14210.007763633406,
      B17_same_reacted_mass_preISC_local_R2_after_J=7105.003881816703,
      note='Same reacted mass and homogeneous degradation only; native feedback changes masses/times.'),
    risks=['Gas chemical energy must remain in gas fuel/R3/outflow ledgers; no hidden sink.',
           'Prior040 gate.8 and048 access120 overheated. Gate.70 alone is not evidence of improvement.',
           'Cold warmup, vent130..150, self-heating and first-two shape require fresh CUDA checks.'],
    unchanged=['full finite electrical/chemical/volatile inventories','heater052',
      'all thermal coefficients and gas routes052','native core and minstep.005'])
c['name']='FSRI30 candidate053: finite chemical/electrical pulse repartition'
c['metadata']['selfheat_trial053']=proposal
target.mkdir()
for name,v in [('contract.json',c),('proposal.json',proposal)]:
    (target/name).write_text(json.dumps(v,indent=2)+'\n')
prev=json.loads((seed/'result.json').read_text())
result=dict(status='prepared',calibrated=False,fresh_from_zero=True,end_s=2220,
    seed_trial=seed.name,probe_executable=prev['probe_executable'],probe_sha256=prev['probe_sha256'],
    stage='Fresh first-two-event candidate; finite chemical/electrical repartition',
    reason='Seed052: local R2 share.70->.35, explicit gas chemical share.30->.65; '
      'ISC gate.50->.70; access240->120, R1x1.6,R2x1.3. Same finite inventories, '
      'heater and all thermal/gas paths. Candidate, not validation.')
(target/'result.json').write_text(json.dumps(result,indent=2)+'\n')
s=(ROOT/'trial-049-preburst-access/isolated.cpp').read_text()
s=s.replace('candidateE55q33','candidate053').replace(
    '1.1467324715530893e-05,75000.,1.1969774694799411,240.',
    f'{law["reaction_rate_per_s"]:.17g},75000.,{law["degradation_rate_per_s"]/.00012070217496001503:.17g},120.')
s=s.replace('p.gas_chemical_fraction=.30','p.gas_chemical_fraction=.65')
(target/'isolated.cpp').write_text(s)
print(json.dumps(proposal,indent=2))
