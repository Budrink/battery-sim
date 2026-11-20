"""Single-coordinate fresh candidate: finite volatile release rate, seed043."""
import copy, hashlib, json
from pathlib import Path
root=Path(__file__).resolve().parent
seed=root/'trial-043-gas-energy-partition'
trial=root/'trial-044-volatile-release-rate'
trial.mkdir(exist_ok=False)
c=json.loads((seed/'contract.json').read_text())
v=c['battery_models'][0]['contents']['conversion']['volatile_phase']
before=v['relaxation_per_s']; v['relaxation_per_s']=before*2
proposal=dict(seed=seed.name,coordinate='contents.conversion.volatile_phase.relaxation_per_s',before=before,after=v['relaxation_per_s'],
 explanation='Rate is per second, not a 13-second time constant. Test faster finite liquid/vapor exchange, with saturation, pressure, latent heat and vent feedback retained. Not guaranteed to increase release if vent-limited.',
 unchanged=['all finite mass/chemical/charge stocks','boiling curve and latent heat','R1/R2/ISC','shell contacts and films','fixture gas geometry','numerics and RNG'],
 evidence043=dict(second_B10_peak_C=679.7130917829764,second_B17_peak_C=749.0228632056054,B17_front400_s=2155.1505025009533,
 at2170=dict(B17_core_C=1033.0461765686441,B17_liquid_g=2.745451680790026,B10_gas_C=675.1811835782054)),
 scale_estimate=dict(whole_shell_capacity_J_K=3.215,energy_for_100K_J=321.5,volatile_fuel_for_100K_shell_g=321.5/v['chemical_j_per_kg']*1000,
 caveat='Shell-only lower bound, excludes transient transport/losses. Finite-stock mechanism screen, not a predicted trajectory.'),
 calibrated=False)
c['metadata']['selfheat_trial044']=proposal
c['name']='FSRI30 self-heating candidate 044: finite volatile release rate'
(trial/'contract.json').write_text(json.dumps(c,indent=2)+'\n')
(trial/'proposal.json').write_text(json.dumps(proposal,indent=2)+'\n')
old=json.loads((seed/'result.json').read_text())
result=dict(status='prepared',calibrated=False,fresh_from_zero=True,end_s=2220,seed_trial=seed.name,
 probe_executable=old['probe_executable'],probe_sha256=old['probe_sha256'],stage='Fresh first-two-event calibration; finite volatile release sensitivity',
 reason='Seed043; only volatile relaxation rate x2 (13.079 -> 26.158 per second). Same finite stocks, saturation curve, latent heat, vent geometry, chemistry kinetics, contacts and numerical settings. Tests whether delayed fuel delivery weakens both second shell peaks. Not validation.')
(trial/'result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(proposal,indent=2))
