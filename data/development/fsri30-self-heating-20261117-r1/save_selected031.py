"""Retain the selected approximate first-two fit with its unresolved errors."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
sys.path.insert(0, str(REPO / 'scripts'))
from model_evidence import digest, record

STD = ROOT / 'trial-031-short-conductive-pulse'
CUT = ROOT / 'trial-036-selected031-cut165'
FINE = ROOT / 'trial-037-selected031-gas-quarter-ms'

def read(path):
    return json.loads(path.read_text())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def create(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write('\n')

selection = read(ROOT / 'selected031-priority-assessment.json')
numerical = read(FINE / 'numerical-comparison.json')
boundary = read(CUT / 'qualification-audit.json')
standard = read(STD / 'qualification-audit.json')
isolated = read(STD / 'isolated-check.json')
vent = read(STD / 'early-vent-evidence.json')
assert selection['required_checks_pass']
assert numerical['accepted'] and standard['accepted']
assert boundary['accepted'] and boundary['heater_off_accepted']
assert isolated['cold100_cools'] and isolated['hot165_accelerates']
assert vent['real_outward_mass_flow']
protected = {
    'examples/contracts/module-4x4.json': '0d5c50637ba8b64c71b072a1d692ecd4e4960149e5d1d64f6cae73d63125399d',
    'examples/contracts/fsri30-best-076.json': '3ad3b87d5b1f17155b1393f4e53f836824412d306920502f5cd66b72866dc771',
    'examples/contracts/fsri30-selfheat-candidate-006.json': '59020f076754b0c30ac0d82f8e3521ddd86e9c95632ea5740c5687b604e5755d'}
assert all(sha(REPO / p) == h for p, h in protected.items())
plan = read(ROOT / 'plan.json')
assert sha(ROOT / 'probe') == plan['probe_sha256']
contract = read(STD / 'contract.json')
config = REPO / 'examples/contracts/fsri30-selfheat-first-two-031.json'
assert not config.exists(), 'Never overwrite an exported configuration'
assert not config.with_suffix('.provenance.json').exists()

# Store material/contact parameters separately from fixture gas routes and valves.
compatibility = dict(fixture='FSRI30 explicit 30-cylinder reconstruction, no bottom purge',
                     stage='fresh-from-zero, original physical time, first two events',
                     geometry_sha256=digest(contract['assembly']),
                     boundary_sha256=digest(contract['conditions']),
                     numerical_contract_sha256=digest(contract['numerics']))
evidence = dict(full_warmup_validation=True, conditioned_transport_diagnostic=False,
                numerical_checks=dict(accepted=True, report=str(FINE / 'numerical-comparison.json')),
                heater_off_check=str(CUT / 'qualification-audit.json'),
                isolated_check=str(STD / 'isolated-check.json'),
                selection=str(ROOT / 'selected031-priority-assessment.json'),
                strict_exploratory_report=str(STD / 'first-two-report.json'),
                independent_validation=dict(accepted=False),
                interpretation='Selected approximate fit under user priorities; auxiliary errors retained. Not universal material data or independent validation.')
model = contract['battery_models'][0]
material = dict(contents=model['contents'], shell=model['shell'])
fixture = dict(weak_valve_pressure_factor=.22, plate_reference_opening_pressure_pa=3e6,
               weak_valve_reference_threshold_pa=660000,
               source_contract=str(config), assembly_sha256=digest(contract['assembly']),
               conditions_sha256=digest(contract['conditions']),
               fitted_gas_routes_transferable=False,
               changes_from076=str(STD / 'parameter-changes-from076.json'))
records = {}
for kind, scope, parameters in [
    ('constitutive_law', 'fsri30-unidentified-18650-selfheat031', material),
    ('geometry_prior', 'fsri30-selfheat031-fixture', fixture),
    ('numerical_method', 'fsri30-selfheat031-exposure500', plan['runtime_environment'])]:
    records[kind] = record(kind, scope, parameters, evidence, compatibility=compatibility,
                           qualification='numerically_verified', producer_core=plan['probe_sha256'],
                           activate_development=True)
with config.open('xb') as stream:
    stream.write((STD / 'contract.json').read_bytes())
assert sha(config) == sha(STD / 'contract.json')
selection.update(status='Selected approximate fit; boundary and gas-sensitivity checks passed',
                 boundary_checks_pending=False, numerical_replay_pending=False,
                 boundary_check=str(CUT / 'qualification-audit.json'),
                 numerical_check=str(FINE / 'numerical-comparison.json'),
                 exported_configuration=str(config))
(ROOT / 'selected031-priority-assessment.json').write_text(json.dumps(selection, indent=2) + '\n')
provenance = dict(status=selection['status'], configuration=str(config.relative_to(REPO)),
                  contract_sha256=sha(config), probe_sha256=sha(ROOT / 'probe'),
                  runtime_environment=plan['runtime_environment'],
                  selected_trial=str(STD), boundary_trial=str(CUT), numerical_trial=str(FINE),
                  original_seed='fsri30-best-076; same finite inventories and fixture routes',
                  experimental_comparison=read(STD / 'first-two-report.json'),
                  selection=selection, numerical_checks=numerical,
                  heater_off_checks=boundary, early_vent=vent,
                  registry_records=records, protected_hashes=protected,
                  calibrated=False, independent_validation=False,
                  qualification='numerically_verified approximate calibration',
                  embedded_provenance_note='Export is byte-identical to the measured contract; historical embedded notes are retained. This sidecar records the current parameter changes and evidence.',
                  registry_flag_note='Registry calibrated/validated flags require independent validation; selecting this fit does not assert it.',
                  limits='T4/B17 sensor mapping unconfirmed. Auxiliary B17 prefront/drift and B10 second response errors remain. Later waves not calibrated.')
create(config.with_suffix('.provenance.json'), provenance)
create(ROOT / 'selected031-export.json', provenance)
status = dict(status='completed candidate', active_trial=str(STD),
              stage='Selected first-two fit; heater-off and gas-sensitivity checks passed',
              reason='Vent130C and preburst self-heating corrected; auxiliary fit errors retained in report')
(ROOT / 'status.tmp').write_text(json.dumps(status, indent=2) + '\n')
(ROOT / 'status.tmp').replace(ROOT / 'status.json')
print(json.dumps(dict(configuration=str(config), registry_records=records), indent=2))
