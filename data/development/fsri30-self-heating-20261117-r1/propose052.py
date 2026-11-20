"""Increase the complete spent core-shell-gas thermal path, no energy change."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
seed=ROOT/'trial-050-spent-contact';target=ROOT/'trial-052-thermal-throughput'
assert not target.exists()
c=json.loads((seed/'contract.json').read_text());contact=c['battery_models'][0]['shell']['contents_connectivity_per_m2'];assert contact['destroyed_background_conductance_w_per_k']==32
contact['destroyed_background_conductance_w_per_k']*=1.2
count=0
for edge in c['assembly']['gas_network']['thermal_contacts']:
 if edge.get('port_id','').startswith('B') and ':case:' in edge['port_id']:
  law=edge['heat_exchange'];assert abs(law['h_w_per_m2_k']-4)<1e-12 and abs(law['c4_w_per_m2_k4']-4.32e-8)<1e-20
  law['h_w_per_m2_k']*=1.2;law['c4_w_per_m2_k4']*=1.2;count+=1
assert count==4960
proposal=dict(seed=seed.name,calibrated=False,scale=1.2,spent_contact_before=32,spent_contact_after=38.4,battery_shell_gas_contacts=count,gas_h_before=4,gas_h_after=4.8,gas_c4_before=4.32e-8,gas_c4_after=5.184e-8,rationale='050 weakened spent contact lowers early shell temperature but retains heat in core; late tail596.67C vs569.87C. Increase both thermal resistive-path conductances by20%, approximately preserving their ratio while increasing heat removal. Expect greater chamber/surface heat transfer to affect B17 plateau/timing. Fixed-boundary reasoning only; full gas feedback requires fresh CUDA.',unchanged=['all R1/R2/ISC including access240 and gate.50','finite chemical/electrical/volatile inventories','intact solid contact law and heater046','gas mass routes and numerical constraints','case thermal films'],self_heating='Native isolated049 screen still applies to chemistry; fresh051 is paired050 only. Any promotion of052 additionally requires its own heater-off boundary.')
c['name']='FSRI30 candidate052: faster spent core-shell-gas heat transfer';c['metadata']['selfheat_trial052']=proposal;target.mkdir()
for name,v in [('contract.json',c),('proposal.json',proposal)]: (target/name).write_text(json.dumps(v,indent=2)+'\n')
prev=json.loads((seed/'result.json').read_text());result=dict(status='prepared',calibrated=False,fresh_from_zero=True,end_s=2220,seed_trial=seed.name,probe_executable=prev['probe_executable'],probe_sha256=prev['probe_sha256'],stage='Fresh first-two-event calibration; thermal path x1.2, chemistry unchanged',reason='Seed050: spent contact32->38.4 and all battery gas films x1.2. Increase whole heat removal path, preserve finite energy and autonomous R2 law. Fresh candidate; boundary qualification still required.')
(target/'result.json').write_text(json.dumps(result,indent=2)+'\n');print('prepared only',target)
