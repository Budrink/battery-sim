"""Predeclared McMaster whole-protocol electrical checks with free SOC.

Same source cell, new whole protocols. No thermal, aging or independent-cell
qualification; no parameter fit or source-Ah feedback into the SOC prediction.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from .characterization import load
from .frozen_aging_validation import content_hash
from .polarization import variable_resistance
from .sources import digest, save
from .turnigy import MODEL

SOURCES = {
    'lg-inr18650hg2': dict(groups=('0degC','10degC'), cutoff_a=.05,
        readme='Readme file - Description of Experimental Tests.txt',
        protocol='PausCycl', expected_files=2, throughput_min_ah=.3,
        scope='0/10C whole PausCycl protocols on the same HG2 source cell; measured shell conditions impedance; no thermal/aging/native qualification'),
    MODEL: dict(groups=('25 degC','40 degC'), cutoff_a=.005,
                readme='Readme Turnigy Graphene 5000mAh 65C cell.txt'),
    'samsung-inr21700-30t': dict(groups=('25degC','40degC'), cutoff_a=.01,
                               readme='Readme IN21700-30T.txt'),
    'panasonic-ncr18650pf': dict(groups=('25degC','10degC'), cutoff_a=.05,
        readme='Panasonic 18650PF Data/Readme file - desc of tests performed.txt',
        protocol='standalone_LA92',expected_files=2,throughput_min_ah=2.,
        scope='10/25C standalone LA92 protocols on the same Panasonic source cell; composite aliases excluded; no thermal/aging/native qualification'),
}


def select_files(policy, spec):
    files=[]
    for row in policy['files']:
        if row['role']!='final_validation':continue
        groups=[g for g in spec['groups'] if '/'+g+'/' in row['path']]
        if len(groups)!=1:continue
        group=groups[0]
        selected=('_PausCycl_' in row['path'] if spec.get('protocol')=='PausCycl' else
                  Path(row['path']).name.endswith(group+'_LA92_Pan18650PF.mat')
                  if spec.get('protocol')=='standalone_LA92'
                  else any(k in row['path'] for k in ('_Mixed7_','_Mixed8_')))
        if selected:files.append(dict(row,temperature_group=group))
    return files


def prepare(profile_path, destination, output, model_id=MODEL, groups=None):
    wrapper = json.loads(profile_path.read_text());profile=wrapper.get('parameters',wrapper)
    if model_id not in SOURCES or wrapper['model_id'] != model_id:
        raise ValueError('Frozen unopened model-specific candidate required')
    # Independence belongs to a whole file, not a global profile flag: a model
    # may have already opened warm tests while its cold tests remain sealed.
    spec=dict(SOURCES[model_id])
    if groups is not None:
        if not groups or len(set(groups))!=len(groups):raise ValueError('Distinct nonempty groups required')
        spec['groups']=tuple(groups)
        spec['expected_files']=len(groups)*(1 if spec.get('protocol') in ('PausCycl','standalone_LA92') else 2)
        spec['scope']=f'{list(groups)} whole protocols on the same {model_id} source cell; measured shell may condition impedance; no thermal/aging/native qualification'
    policy_path = Path(profile['split_policy']['path'])
    policy = json.loads(policy_path.read_text())
    if policy['model_id'] != model_id:
        raise ValueError('Validation partition belongs to a different model')
    if any(profile['temperature_groups'][g].get('current_interpolation')!='right_hold' for g in spec['groups']):
        raise ValueError('Warm parameters must use the audited source current convention')
    root = Path(profile['source'])
    files=select_files(policy,spec)
    if len(files) != spec.get('expected_files',4) or any(r['previously_scored'] for r in files):
        raise ValueError('Expected model-specific previously unviewed whole protocols')
    for receipt_path in destination.glob('*.access.json'):
        receipt = json.loads(receipt_path.read_text())
        if set(r['path'] for r in files) & set(x for x in receipt.get('files', []) if isinstance(x, str)):
            raise ValueError('Final protocol already exposed')
    for r in files:
        if digest(root/r['path']) != r['sha256']:
            raise ValueError('Final source changed')
    readme = root/'raw'/spec['readme']
    code = ['frozen_turnigy_validation.py', 'characterization.py', 'polarization.py',
            'sources.py', 'turnigy.py', 'frozen_aging_validation.py']
    plan = dict(model_id=model_id, profile_path=str(profile_path), profile_sha256=digest(profile_path),
        policy_path=str(policy_path), policy_sha256=digest(policy_path), source=str(root), files=files,
        readme=str(readme), readme_sha256=digest(readme), output=str(output),
        code={str(Path(__file__).with_name(n)): digest(Path(__file__).with_name(n)) for n in code},
        scope=spec.get('scope','25/40C four whole Mixed7/8 protocols on the same physical source cell; no thermal/aging/native qualification'),
        initial_condition=f"SOC=1 after publisher-declared4.2V/{spec['cutoff_a']}A charge; each initialRC=R(Tfirst,SOC1)*{spec['cutoff_a']}A; no fitted SOC offset or subsequent reset; initial relaxation during chamber equilibration unknown",
        charge_cutoff_a=spec['cutoff_a'],remaining_final_protocols=policy['counts']['final_validation']-len(files),
        current_convention='Right-held input as selected from fit HPPC counter audit; full history, no sourceAh input toSOC',
        acceptance=dict(time_rmse_v_max=.05, row_rmse_v_max=.075, max_abs_v_max=.25,
            soc_min=-.03, soc_max=1.03, absolute_throughput_ah_min=spec.get('throughput_min_ah',3.), max_input_gap_s=20.,
            counter_error_ah_max=.03, rc_residual_j_max=1e-6),
        tolerance_scope='Predeclared engineering limits, not instrument accuracy',
        after_opening='No refit on these outcomes; subsequent tuning spends independence',
        created_at=datetime.now(timezone.utc).isoformat())
    destination.mkdir(parents=True, exist_ok=True)
    path = destination/(content_hash(plan)+'.json')
    with path.open('x') as stream:
        json.dump(plan, stream, indent=2); stream.write('\n')
    return path


def verify(path):
    plan = json.loads(path.read_text())
    if content_hash(plan) != path.stem:
        raise ValueError('Validation plan changed')
    for key in ('profile', 'policy'):
        if digest(Path(plan[key+'_path'])) != plan[key+'_sha256']:
            raise ValueError('Frozen '+key+' changed')
    if digest(Path(plan['readme'])) != plan['readme_sha256']:
        raise ValueError('Boundary evidence changed')
    for name, expected in plan['code'].items():
        if digest(Path(name)) != expected:
            raise ValueError('Frozen validation code changed')
    for row in plan['files']:
        if digest(Path(plan['source'])/row['path']) != row['sha256']:
            raise ValueError('Frozen final source changed')
    return plan


def simulate(model, trace, charge_cutoff_a=.005):
    if not np.isfinite(charge_cutoff_a) or charge_cutoff_a<0:
        raise ValueError('Finite nonnegative source charge cutoff required')
    t, i = trace['time'], trace['current']
    dt = np.diff(t)
    if np.any(dt < 0) or t[-1] <= t[0]:
        raise ValueError('Invalid full source clock')
    charge = np.r_[0., np.cumsum(dt*i[1:]/3600)]
    soc = 1 + charge/model['c20_discharge_capacity_ah']
    delta_t=(trace['temperature_c']-model['temperature_reference_c']
             if 'temperature_reference_c' in model else np.zeros(len(t)))
    branches=model.get('temperature_rc_branches')
    if branches is None and 'rc_branches' in model:
        branches=[dict(r1_reference_ohm=b['resistance_ohm'],capacitance_f=b['capacitance_f']) for b in model['rc_branches']]
    if branches is None:
        branches=[dict(model,capacitance_f=model['polarization_capacitance_f'])]
    rc=None
    for branch in branches:
        resistance=(np.exp(np.interp(soc,branch['r1_soc'],np.log(branch['r1_ohm_by_soc'])))
                    if 'r1_soc' in branch else np.full(len(t),branch.get('r1_reference_ohm',branch.get('r1_ohm'))))
        resistance=resistance*np.exp(-branch.get('r1_alpha_per_k',0.)*delta_t)
        account=variable_resistance(t,i,resistance[1:],branch['capacitance_f'],
            initial_v=resistance[0]*charge_cutoff_a,interpolation='right_hold')
        if rc is None:
            rc={key:value.copy() if isinstance(value,np.ndarray) else value for key,value in account.items()}
        else:
            for key in ('voltage_v','branch_work_j','resistor_heat_j','capacitor_energy_j','residual_j'):
                rc[key]+=account[key]
            rc['state_max_error_v']=max(rc['state_max_error_v'],account['state_max_error_v'])
    scale=model.get('instantaneous_current_scale_a')
    drive=i if scale is None else scale*np.arcsinh(i/scale)
    fast_drop=drive*np.interp(soc,model['soc'],model['r0_ohm'])*np.exp(-model.get('r0_alpha_per_k',0.)*delta_t)
    v=np.interp(soc,model['soc'],model['ocv_v'])+fast_drop+rc['voltage_v']
    error = v-trace['voltage']
    metrics = dict(row_rmse_v=float(np.sqrt(np.mean(error**2))),
        time_rmse_v=float(np.sqrt(np.trapz(error**2,t)/(t[-1]-t[0]))),
        max_abs_v=float(abs(error).max()), bias_v=float(error.mean()),
        absolute_throughput_ah=float(np.sum(dt*abs(i[1:]))/3600),
        soc_min=float(soc.min()), soc_max=float(soc.max()),
        soc_outside_table_rows=int(np.sum((soc<0)|(soc>1))),
        max_input_gap_s=float(dt.max()),
        counter_error_ah=float(abs(charge-(trace['ah']-trace['ah'][0])).max()),
        rc_residual_j=float(abs(rc['residual_j']).max()), rows=len(t), duration_s=float(t[-1]-t[0]),
        rc_work_j=float(rc['branch_work_j'].sum()), rc_heat_j=float(rc['resistor_heat_j'].sum()),
        rc_storage_change_j=float(rc['capacitor_energy_j'][-1]-rc['capacitor_energy_j'][0]),
        fast_drop_heat_j=float(np.sum(dt*i[1:]*fast_drop[1:])))
    return metrics, v, soc, rc


def execute(path):
    plan = verify(path)
    out = Path(plan['output']); out.mkdir(parents=True, exist_ok=False)
    save(out/'plan.json', plan)
    (out/'frozen-profile.json').write_bytes(Path(plan['profile_path']).read_bytes())
    if digest(out/'frozen-profile.json') != plan['profile_sha256']:
        raise ValueError('Profile changed before decoding')
    wrapper = json.loads((out/'frozen-profile.json').read_text());profile=wrapper.get('parameters',wrapper)
    archive = out/'frozen-source'; archive.mkdir()
    for name, expected in plan['code'].items():
        target = archive/Path(name).name; target.write_bytes(Path(name).read_bytes())
        if digest(target) != expected:
            raise ValueError('Code changed before decoding')
    receipt = dict(plan=str(path), profile_sha256=plan['profile_sha256'],
        files=[r['path'] for r in plan['files']], opened_at=datetime.now(timezone.utc).isoformat(),
        meaning='Targets exposed now, including any failed decoding; independence cannot be reset')
    with path.with_suffix('.access.json').open('x') as stream:
        json.dump(receipt, stream, indent=2); stream.write('\n')
    save(out/'observation-access.json', receipt)
    cases, curves = {}, []
    limits = plan['acceptance']
    for row in plan['files']:
        name = row['path']; group = row.get('temperature_group',Path(name).parts[1])
        try:
            trace = load(Path(plan['source'])/name)
            result, voltage, soc, rc = simulate(profile['temperature_groups'][group], trace,plan.get('charge_cutoff_a',.005))
            gates = {k:result[k] <= limits[k+'_max'] for k in ('row_rmse_v','time_rmse_v','max_abs_v','counter_error_ah','rc_residual_j')}
            gates.update(excitation=result['absolute_throughput_ah']>=limits['absolute_throughput_ah_min'],
                lower_soc=result['soc_min']>=limits['soc_min'], upper_soc=result['soc_max']<=limits['soc_max'],
                complete_input=result['max_input_gap_s']<=limits['max_input_gap_s'])
            result.update(accepted=all(gates.values()), gates=gates)
            np.savez_compressed(out/(Path(name).stem+'.npz'), time_s=trace['time'], current_a=trace['current'],
                measured_voltage_v=trace['voltage'], predicted_voltage_v=voltage, soc=soc,
                rc_work_j=rc['branch_work_j'], rc_heat_j=rc['resistor_heat_j'], rc_energy_j=rc['capacitor_energy_j'])
            ids = np.unique(np.linspace(0,len(soc)-1,min(1800,len(soc))).astype(int))
            curves.append(dict(id=name,split='Frozen final whole protocol',time_s=trace['time'][ids].tolist(),
                measured_voltage_v=trace['voltage'][ids].tolist(),predicted_voltage_v=voltage[ids].tolist(),voltage_rmse_v=result['row_rmse_v']))
        except (ValueError, KeyError) as error:
            result = dict(accepted=False,error=str(error),scope='Whole protocol failed; no selected prefix substituted')
        cases[name] = result
        print(name, result, flush=True)
        save(out/'report.json',dict(cases=cases,scope=plan['scope']))
    unchanged = digest(Path(plan['profile_path'])) == plan['profile_sha256']
    result = dict(accepted=unchanged and all(r['accepted'] for r in cases.values()), cases=cases,
        parameters_unchanged=unchanged, scope=plan['scope'], plan=str(path), native_installed=False,
        independent_physical_cell=False, full_electrothermal_validation=False)
    save(out/'report.json',result)
    save(out/'status.json',dict(kind='electrical',model=plan['model_id'],run=out.name,cases=curves,
        status='frozen validation passed' if result['accepted'] else 'frozen validation failed',
        stage=plan['scope'],holdout=f"{len(plan['files'])} final files opened; {plan.get('remaining_final_protocols',46)} files unread (aliases are not independent experiments)",
        assessment='Full current integration; no SOC reset/target feedback; parameters frozen'))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='action',required=True)
    a = sub.add_parser('prepare')
    for name in ('profile','destination','output'): a.add_argument(name,type=Path)
    a.add_argument('--model-id',choices=list(SOURCES),default=MODEL)
    a = sub.add_parser('execute'); a.add_argument('plan',type=Path)
    args = p.parse_args()
    if args.action == 'prepare': print(prepare(args.profile,args.destination,args.output,args.model_id))
    else: print(json.dumps(execute(args.plan),indent=2))
