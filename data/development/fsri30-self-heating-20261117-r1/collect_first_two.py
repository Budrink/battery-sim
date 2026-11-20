"""Compact same-core fresh-run evidence, no cached-state or ranking promotion."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SHA='56e92c7cd449163b4bf8cb321f495a844fbefe5bccccfd075b59cb8e177f4959'
records=[]
for folder in sorted(ROOT.glob('trial-*')):
    if not (folder/'first-two-report.json').exists():continue
    result=json.loads((folder/'result.json').read_text())
    if result.get('probe_sha256')!=SHA or not result.get('fresh_from_zero'):continue
    report=json.loads((folder/'first-two-report.json').read_text())
    if report['end_s']<2220:continue
    contract=json.loads((folder/'contract.json').read_text())
    model=contract['battery_models'][0];law=model['contents']['conversion']
    record=dict(trial=folder.name,status=result['status'],core_sha256=SHA,
        chemistry={k:law[k] for k in ['degradation_rate_per_s','degradation_activation_j_per_mol','degradation_access_time_s','reaction_rate_per_s','reaction_activation_j_per_mol','gas_chemical_fraction','full_charge_energy_j','net_heat_j_per_kg']},
        ISC=law['internal_short'],spent_contact=model['shell']['contents_connectivity_per_m2']['destroyed_background_conductance_w_per_k'],
        measured=report['measured'],checks=report['checks'],passes=report['passes'])
    records.append(record)
(ROOT/'first-two-evidence-table.json').write_text(json.dumps(dict(scope=__doc__,records=records),indent=2)+'\n')
print('same-core full fresh runs:',len(records))
