"""Restore slow hot access; align preburst degradation and chemical clocks."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
seed=ROOT/'trial-047-preburst-r2-gain';target=ROOT/'trial-049-preburst-access'
assert not target.exists()
c=json.loads((seed/'contract.json').read_text());law=c['battery_models'][0]['contents']['conversion']
scan=json.loads((ROOT/'clock-proposal049.json').read_text());choice=min(scan['scan'],key=lambda r:r['score']);assert choice['access_s']==240
before={k:law[k] for k in ['degradation_access_time_s','degradation_rate_per_s','reaction_rate_per_s']}
law['degradation_rate_per_s']*=choice['r1_factor'];law['reaction_rate_per_s']*=choice['r2_factor']
proposal=dict(seed=seed.name,rejected_predecessor='trial-048-access-clock',calibrated=False,before=before,after={k:law[k] for k in before},conditional_estimate=choice,scope=scan['scope'],rationale='048 fixed first timing but accelerated the protected tail and reheated shell to720C. Restore047 access240s; advance preburst accumulated degradation with R1 x1.65 and compensate R2 x.725. Same gate and finite stocks; hot asymptotic release remains capped at1/240s.',unchanged=['heater046','finite electrical/chemical/volatile inventories','ISC gate .50, full .5005, tau .05','gas films, geometry, contacts','numerical core and minimum step .005'])
c['name']='FSRI30 candidate049: early degradation, slow protected tail';c['metadata']['selfheat_trial049']=proposal;target.mkdir()
for name,value in [('contract.json',c),('proposal.json',proposal)]: (target/name).write_text(json.dumps(value,indent=2)+'\n')
prev=json.loads((seed/'result.json').read_text());result=dict(status='prepared',calibrated=False,fresh_from_zero=True,end_s=2220,seed_trial=seed.name,probe_executable=prev['probe_executable'],probe_sha256=prev['probe_sha256'],stage='Fresh first-two-event calibration; slow tail / preburst access',reason='Seed047: keep access240s after048 tail overheated. R1 reference x1.65, R2 x.725; unchanged cold heater, finite stocks and .50 ISC gate. Vent accepted130..150C. Conditional proposal, not validation.')
(target/'result.json').write_text(json.dumps(result,indent=2)+'\n')
s=(seed/'isolated.cpp').read_text().replace('1.5816999607628807e-05,75000.,0.72544089059390338,240.',f'{law["reaction_rate_per_s"]:.17g},75000.,{law["degradation_rate_per_s"]/.00012070217496001503:.17g},240.')
assert s!=(seed/'isolated.cpp').read_text();(target/'isolated.cpp').write_text(s)
print(json.dumps(proposal,indent=2))
