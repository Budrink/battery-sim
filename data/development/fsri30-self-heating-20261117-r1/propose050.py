"""Single constitutive parameter diagnostic: spent contents-shell conductance.
049 kinetic law and finite inventories are preserved. Fresh CUDA required.
"""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
seed=ROOT/'trial-049-preburst-access';target=ROOT/'trial-050-spent-contact'
assert not target.exists()
c=json.loads((seed/'contract.json').read_text());contact=c['battery_models'][0]['shell']['contents_connectivity_per_m2'];old=contact['destroyed_background_conductance_w_per_k'];assert old==44.
contact['destroyed_background_conductance_w_per_k']=32.
proposal=dict(seed=seed.name,calibrated=False,changed_field='battery_models[0].shell.contents_connectivity_per_m2.destroyed_background_conductance_w_per_k',before=old,after=32.,relative_change=32/old-1,rationale='049 first front/peak timing good but early tail647C vs620C, late tail611C vs570C; B17 early chemical shoulder before correctly timed peak2163s. Reduce post-destruction core-to-shell supply; finite energy stays in core or exits through explicitly balanced paths. Reduced chamber heating may delay B17 chemical acceleration. Fresh result required; not a guaranteed shift.',unchanged=['all R1/R2 and ISC parameters from049','all finite chemical/electrical/volatile stocks','cold and intact contact law, shell damage law','heater046, gas films/geometry','qualified numerical core, minstep .005'],mechanism_check_source=str(seed/'isolated-check.json'),boundary_check='Full fresh heater-off test required before promotion; isolated screen alone is insufficient.')
c['name']='FSRI30 candidate050: weaker spent thermal contact, unchanged self-heating';c['metadata']['selfheat_trial050']=proposal;target.mkdir()
for name,value in [('contract.json',c),('proposal.json',proposal)]: (target/name).write_text(json.dumps(value,indent=2)+'\n')
prev=json.loads((seed/'result.json').read_text());result=dict(status='prepared',calibrated=False,fresh_from_zero=True,end_s=2220,seed_trial=seed.name,probe_executable=prev['probe_executable'],probe_sha256=prev['probe_sha256'],stage='Fresh first-two-event calibration; spent contact44->32, R2 unchanged',reason='Seed049; only spent contents-shell contact44->32. Same R1/R2 self-heating, ISC, finite stocks, cold heater and gas paths. Test cooling/B17 delay; full heater-off boundary still required.')
(target/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(proposal,indent=2))
