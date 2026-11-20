"""Fresh048: synchronize access and reaction; finite stocks and heater unchanged."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
seed=ROOT/'trial-047-preburst-r2-gain';target=ROOT/'trial-048-access-clock'
assert not target.exists()
c=json.loads((seed/'contract.json').read_text());law=c['battery_models'][0]['contents']['conversion']
scan=json.loads((ROOT/'clock-proposal048.json').read_text());choice=min(scan['scan'],key=lambda r:r['score'])
assert choice['access_s']==120
before={k:law[k] for k in ['degradation_access_time_s','degradation_rate_per_s','reaction_rate_per_s']}
law['degradation_access_time_s']=choice['access_s'];law['degradation_rate_per_s']*=choice['r1_factor'];law['reaction_rate_per_s']*=choice['r2_factor']
proposal=dict(seed=seed.name,calibrated=False,before=before,after={k:law[k] for k in before},conditional_estimate=choice,
 scope=scan['scope'], rationale='047 chemical runaway around1760 but .50 ISC gate only1804: two-stage shell rise. Shorten access240->120s; preserve cold R1 integral through1500s with reference rate x.960752. R2 x.925 compensates faster feed to preserve chemical onset approximately. Tail release is also affected: fresh two-event check required.',
 unchanged=['heater046','finite electrical/chemical/volatile inventories','ISC gate .50, full .5005, tau .05','gas films, geometry, contacts','numerical core and minimum step .005'])
c['name']='FSRI30 candidate048: synchronized finite access and reaction';c['metadata']['selfheat_trial048']=proposal
target.mkdir()
for name,value in [('contract.json',c),('proposal.json',proposal)]: (target/name).write_text(json.dumps(value,indent=2)+'\n')
prev=json.loads((seed/'result.json').read_text());result=dict(status='prepared',calibrated=False,fresh_from_zero=True,end_s=2220,seed_trial=seed.name,probe_executable=prev['probe_executable'],probe_sha256=prev['probe_sha256'],stage='Fresh first-two-event calibration; synchronized R1 access / R2 onset',reason='Seed047: access240->120s; R1 reference x.960752, R2 x.925. Preserve cold heater, finite stocks and .50 ISC gate. Conditional proposal; tail and second event require fresh qualification.')
(target/'result.json').write_text(json.dumps(result,indent=2)+'\n')
s=(seed/'isolated.cpp').read_text().replace('1.5816999607628807e-05,75000.,0.72544089059390338,240.',f'{law["reaction_rate_per_s"]:.17g},75000.,{law["degradation_rate_per_s"]/.00012070217496001503:.17g},120.')
assert s!=(seed/'isolated.cpp').read_text();(target/'isolated.cpp').write_text(s)
print(json.dumps(proposal,indent=2))
