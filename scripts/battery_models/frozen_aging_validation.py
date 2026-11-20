"""Predeclared whole-cell checks. No optimizer and no target-dependent selection.

Plans are content-addressed before the first observation is decoded. The access
receipt is persisted first, even if loading fails; that lockbox is then exposed.
Passing only qualifies the named observable/protocol, never the full simulator.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import numpy as np
from .sources import digest, save
from . import samsung_aging, oxford


def content_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def prepare(profile_path, destination, output):
    profile = json.loads(profile_path.read_text())
    model = profile['model_id']
    policy_path = Path(profile['split_policy'])
    policy = json.loads(policy_path.read_text())
    if digest(policy_path) != profile['split_policy_sha256'] or profile['final_validation_opened']:
        raise ValueError('Candidate policy changed or candidate already used final observations')
    if model == samsung_aging.MODEL:
        samsung_aging.allowed(policy,policy['fit'])
        names = ['CONSTANT CURRENT SECOND CELL']
        if policy['final_validation'] != names:
            raise ValueError('Unexpected Samsung final partition')
        scope = 'CC 2.8C fast charge 10-80% SOC / drive-cycle protocol at nominal 25 C; capacity retention only'
    elif model == 'kokam-slpb533459h4':
        oxford.calibration_cells(policy)
        names = list(policy['final_validation'])
        scope = 'Artemis protocol at nominal 40 C; capacity retention only'
    else:
        raise ValueError('Unsupported frozen aging model')
    source = Path(profile['source'])
    if digest(source) != profile['source_sha256']:
        raise ValueError('Source has changed')
    files = [Path(__file__),Path(samsung_aging.__file__) if model == samsung_aging.MODEL else Path(oxford.__file__)]
    if model != samsung_aging.MODEL:
        files.append(Path(__file__).with_name('aging.py'))
    plan = dict(format_version=1,model_id=model,scope=scope,
        profile_path=str(profile_path),profile_sha256=digest(profile_path),
        source=str(source),source_sha256=digest(source),
        policy_path=str(policy_path),policy_sha256=digest(policy_path),
        code={str(p):digest(p) for p in files},final_cells=names,output=str(output),
        acceptance=dict(each_cell_rmse_fraction_max=.03,each_cell_max_abs_fraction_max=.06,
            rationale='Engineering first-pass capacity prediction tolerance: 3 percentage points RMSE and 6 points worst error; not instrument uncertainty'),
        initial_condition='Only the first measured capacity normalizes C0; no subsequent measured capacity feeds prediction',
        scoring='Every published capacity observation; no tail cut, time shift, refit, cell-specific rate, or residual-based exclusion',
        exposure='Published protocol-cycle count; no inferred Ah or equivalent-full-cycle substitution',
        after_opening='Frozen-check evidence only; subsequent fitting against these outcomes spends their independence',
        created_at=datetime.now(timezone.utc).isoformat())
    destination.mkdir(parents=True,exist_ok=True)
    path = destination/(content_hash(plan)+'.json')
    with path.open('x') as stream:
        json.dump(plan,stream,indent=2);stream.write('\n')
    return path


def verify(plan_path):
    plan = json.loads(plan_path.read_text())
    if plan_path.stem != content_hash(plan):
        raise ValueError('Validation plan was modified')
    for key in ('profile','source','policy'):
        path = plan[key+'_path'] if key != 'source' else plan['source']
        if digest(Path(path)) != plan[key+'_sha256']:
            raise ValueError('Frozen '+key+' changed')
    for path, expected in plan['code'].items():
        if digest(Path(path)) != expected:
            raise ValueError('Validation code changed')
    return plan


def execute(plan_path):
    plan = verify(plan_path)
    profile = json.loads(Path(plan['profile_path']).read_text())
    output = Path(plan['output'])
    output.mkdir(parents=True,exist_ok=False)
    save(output/'plan.json',plan)
    receipt = dict(plan=str(plan_path),plan_sha256=digest(plan_path),
        source_sha256=plan['source_sha256'],profile_sha256=plan['profile_sha256'],
        cells=plan['final_cells'],opened_at=datetime.now(timezone.utc).isoformat(),
        interpretation='Observation access starts now; treat cells as exposed even if decoding fails')
    save(output/'observation-access.json',receipt)
    # Persist exposure beside the registry plan too; never rely on volatile UI.
    with plan_path.with_suffix('.access.json').open('x') as stream:
        json.dump(receipt,stream,indent=2);stream.write('\n')
    if plan['model_id'] == samsung_aging.MODEL:
        names = plan['final_cells']
        columns = {c for n in names for c in samsung_aging.COLUMNS[n][:2]}
        cases = samsung_aging._read_columns(Path(plan['source']),names,columns)
        a = profile['coefficients']['CONSTANT CURRENT first cell']['a_protocol']
        predict = lambda n: np.exp(-a*(np.asarray(n)/1000)**profile['power'])
    else:
        cases = oxford.extract(Path(plan['source']),plan['final_cells'])
        p = np.r_[np.log([profile['epsilon'],profile['tau_drive_cycles'],profile['knee_drive_cycles']]),profile['power']]
        predict = lambda n: oxford.response(p,n,profile['family'])
    reports, curves = {}, []
    for case in cases:
        predicted = predict(case['n'])*case['capacity'][0]
        err = (predicted-case['capacity'])/case['capacity'][0]
        rmse, maximum = float(np.sqrt(np.mean(err**2))), float(np.max(abs(err)))
        limits = plan['acceptance']
        passed = rmse <= limits['each_cell_rmse_fraction_max'] and maximum <= limits['each_cell_max_abs_fraction_max']
        reports[case['id']] = dict(accepted=passed,rmse_fraction=rmse,max_abs_fraction=maximum,
            bias_fraction=float(np.mean(err)),checks=len(err),cycle_count_max=float(case['n'][-1]),
            initial_capacity_ah=float(case['capacity'][0]),final_measured_capacity_ah=float(case['capacity'][-1]),
            final_predicted_capacity_ah=float(predicted[-1]))
        curves.append(dict(id=case['id'],split='final independent physical cell',cycle_count=case['n'].tolist(),
            measured_capacity_ah=case['capacity'].tolist(),predicted_capacity_ah=predicted.tolist(),rmse_fraction=rmse))
    accepted = all(r['accepted'] for r in reports.values())
    report = dict(accepted=accepted,scope=plan['scope'],cases=reports,plan=str(plan_path),
        parameters_unchanged=digest(Path(plan['profile_path']))==plan['profile_sha256'],
        native_installed=False,full_electrothermal_validation=False)
    save(output/'report.json',report)
    save(output/'status.json',dict(kind='cycle_aging',model=plan['model_id'],run=output.name,
        status='frozen validation passed' if accepted else 'frozen validation failed',
        stage=plan['scope'],holdout='Final cells opened once against predeclared frozen parameters',
        assessment='No refit; validation scope is capacity retention in this protocol only',cases=curves))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action',required=True)
    p = sub.add_parser('prepare')
    for key in ('profile','destination','output'):
        p.add_argument(key,type=Path)
    p = sub.add_parser('execute');p.add_argument('plan',type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        print(prepare(args.profile,args.destination,args.output))
    else:
        print(json.dumps(execute(args.plan),indent=2))
