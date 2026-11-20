"""Preserve user-selected approximate profile059 without claiming full calibration."""
import json,hashlib,sys
from pathlib import Path
root=Path(__file__).resolve().parents[3]
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'scripts'))
from model_evidence import record,digest
trial=folder/'trial-059-surrogate-timing-anchor'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
result=read(trial/'result.json');audit=read(trial/'qualification-audit.json');fit=read(trial/'first-two-report.json')
assert result['status']=='completed candidate' and audit['accepted']
config=root/'examples/contracts/fsri30-selfheat-selected-059.json'
with config.open('xb') as f:f.write((trial/'contract.json').read_bytes())
c=read(config);plan=read(folder/'plan.json')
evidence=dict(user_selected=True,full_warmup_validation=True,conditioned_transport_diagnostic=False,
 numerical_checks=dict(accepted=True,report=str(trial/'qualification-audit.json')),
 experimental_report=str(trial/'first-two-report.json'),experimental_criteria_pass=fit['passes'],
 failed_experimental_criteria=fit['failed'],independent_validation=dict(accepted=False),
 heater_off_boundary='Not yet recomputed for059. Isolated056 chemistry checks retained; not a full heater-off qualification.',
 interpretation='User-selected approximate first-two fit. Keep remaining errors explicit; not universal material data.')
compat=dict(fixture='FSRI30 explicit 30-cylinder reconstruction, no bottom purge',stage='fresh-from-zero, original physical time, first two events',geometry_sha256=digest(c['assembly']),boundary_sha256=digest(c['conditions']),numerical_contract_sha256=digest(c['numerics']))
records={}
for kind,scope,params in [('constitutive_law','fsri30-unidentified-18650-selfheat059',c['battery_models'][0]),('geometry_prior','fsri30-selfheat059-fixture',dict(assembly=c['assembly'],conditions=c['conditions'],fitted_gas_routes_transferable=False)),('numerical_method','fsri30-selfheat059-exposure500',dict(environment=plan['runtime_environment'],numerics=c['numerics']))]:
 records[kind]=record(kind,scope,params,evidence,compatibility=compat,qualification='numerically_verified',producer_core=result['probe_sha256'],activate_development=True)
manifest=dict(status='User-selected approximate first-two profile059',configuration=str(config.relative_to(root)),contract_sha256=sha(config),selected_trial=str(trial.relative_to(root)),probe_executable=result['probe_executable'],probe_sha256=result['probe_sha256'],runtime_environment=plan['runtime_environment'],registry_records=records,evidence=evidence,calibrated=False,independent_validation=False,embedded_provenance_note='Byte-identical native contract. Historical embedded metadata retained; this sidecar identifies selected059.')
for p in [config.with_suffix('.provenance.json'),folder/'selected059-export.json']:
 with p.open('x') as f:json.dump(manifest,f,indent=2,ensure_ascii=False);f.write('\n')
print(json.dumps({'configuration':str(config),'sha256':sha(config)}))
