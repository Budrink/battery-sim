"""Export a measured timing candidate without replacing selected076 or user JSONs."""
import hashlib,json,shutil
from pathlib import Path
root=Path(__file__).resolve().parent
repo=root.parents[2]
std=root/'trial-012-front-refinement'
boundary=root/'trial-013-refined-cut165'
reports=json.loads((root/'mechanism-report.json').read_text())
standard=json.loads((std/'result.json').read_text())
cut=json.loads((boundary/'boundary-audit.json').read_text())
assert standard['status']=='completed candidate'
assert cut['status']=='completed candidate'
metrics=reports[std.name]['shape_metrics']
reference=reports['experiment']['metrics']
keys=['B10_front400_s','B17_front250_s','B17_front300_s','B17_front400_s']
offsets={k:metrics[k]-reference[k] for k in keys}
timing_pass=all(abs(v)<=10 for v in offsets.values())
width_pass=metrics['B17_rise250_400_s']<=15
heater_pass=(cut['maximum_heater_after_latch_W']==0 and
             cut['pre_ISC_delta']['R2_J']>0 and cut['pre_ISC_delta']['contents_C']>0 and
             cut['pre_ISC_delta']['ISC_J']==0 and cut['pre_ISC_delta']['charge_J']==0 and
             cut['first_post_cut_shell400'] is not None)
audit=json.loads((root/'contract-audit.json').read_text())
for trial in [std,boundary]:
    assert hashlib.sha256((trial/'contract.json').read_bytes()).hexdigest()==audit['trials'][trial.name]['sha256']
protected={'examples/contracts/module-4x4.json':audit['protected_module4x4_sha256'],
           'examples/contracts/fsri30-best-076.json':audit['profile076_sha256']}
for path,digest in protected.items():
    assert hashlib.sha256((repo/path).read_bytes()).hexdigest()==digest
checks={}
for trial in [std,boundary]:
    rows=json.loads((trial/'analysis-cache.json').read_text())['rows']
    meta=json.loads((trial/'result.json').read_text())
    assert rows[-1]['time_s']==meta['time_s']
    ledger=reports[trial.name]['maximum_absolute_ledgers']
    minimum=min(r['minimum_regular_step_s'] for r in rows if r.get('minimum_regular_step_s',0)>0)
    checks[trial.name]={'maximum_absolute_ledgers':ledger,'minimum_regular_step_s':minimum,
                       'average_realtime_factor':meta['time_s']/meta['wall_s']}
    assert minimum>=.005-1e-12
    assert ledger['thermal_residual_j']<1e-5 and ledger['chemical_residual_j']<1e-5
    assert ledger['mass_residual_kg']<1e-10 and ledger['oxygen_residual_kg']<1e-9
assert timing_pass and width_pass and heater_pass, 'Do not export as timing-qualified before all measured checks pass'
config=repo/'examples/contracts/fsri30-selfheat-candidate-012.json'
with config.open('xb') as out:out.write((std/'contract.json').read_bytes())
profile={'status':'secondary timing candidate; not full calibration or independent validation',
 'calibrated':False,'independently_validated':False,'configuration':str(config.relative_to(repo)),
 'contract_sha256':hashlib.sha256(config.read_bytes()).hexdigest(),
 'probe_sha256':audit['probe_sha256'],'runtime_environment':json.loads((root/'plan.json').read_text())['runtime_environment'],
 'seed':'selected076 -> self-heating006 ->008/009/011 ->012',
 'standard_boundary_trial':std.name,'heater_off_trial':boundary.name,
 'timing_offsets_s':offsets,'timing_limit_s':10,'secondary_rise250_400_s':metrics['B17_rise250_400_s'],
 'secondary_rise_limit_s':15,'timing_screen_passed':timing_pass and width_pass,
 'shape_metrics':metrics,'experiment_metrics':reference,'thermocouple_mapping_confirmed':False,
 'heater_off_screen_passed':heater_pass,'heater_off_evidence':cut,
 'isolated_evidence':'isolated-refined-result.json','numerical_checks':checks,
 'early_vent':reports[std.name]['first_vent'],
 'remaining_temperature_offsets_C':{k:metrics[k]-reference[k] for k in
   ['B10_at1790_C','B10_tail1950_2100_C','B17_plateau1900_2100_C']},
 'scope':'First two bursts only, original physical time. Material/contact candidate for this fixture; unchanged stocks, gas geometry and valve. Full coupled refinement and independent validation not claimed.',
 'protected_hashes':protected}
(root/'secondary-timing-candidate.json').write_text(json.dumps(profile,indent=2)+'\n')
for trial in [std,boundary]:
    (trial/'mechanism-summary.json').write_text(json.dumps(reports[trial.name],indent=2)+'\n')
status={'status':'completed candidate','stage':'Secondary timing screen passed; temperature offsets remain; not full validation',
        'active_trial':str(std),'reason':'Paired heater-off boundary verified separately; selected076 preserved'}
temp=root/'status.tmp';temp.write_text(json.dumps(status,indent=2)+'\n');temp.replace(root/'status.json')
print(json.dumps({'exported':str(config),'timing_offsets_s':offsets,'temperature_offsets_C':profile['remaining_temperature_offsets_C']},indent=2))
