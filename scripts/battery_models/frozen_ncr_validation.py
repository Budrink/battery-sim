"""One untouched physical NCR18650B cell, frozen fixed-protocol capacity law."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import numpy as np
from . import ncr18650b
from .sources import digest,save
from .frozen_aging_validation import content_hash,verify


def prepare(profile_path,root,policy_path,destination,output,cell='2_011'):
    profile=json.loads(profile_path.read_text());model=profile['parameters']
    if (profile['model_id']!=ncr18650b.MODEL or model['model_id']!=ncr18650b.MODEL or
            ncr18650b.CONDITIONS.get(model['protocol'],{}).get('kind')!='cycling' or model['final_validation_opened']):
        raise ValueError('Unopened frozen cycling candidate required')
    if model['condition']!=ncr18650b.CONDITIONS[model['protocol']]:raise ValueError('Candidate condition differs from declared protocol')
    source=ncr18650b.Source(root,policy_path);row=source.rows[cell]
    if row['role']!='final_validation':raise ValueError('Cell not in sealed final partition')
    if cell in model['training_cells']+model['development_cells']:raise ValueError('Exposed cell cannot become final')
    record=source.files[row['path']];path=root/row['path']
    if record['status']!='verified' or record['checksum']!='md5:'+row['publisher_md5'] or path.stat().st_size!=row['bytes'] or digest(path)!=record['sha256']:
        raise ValueError('Unverified final source; do not decode')
    for receipt_path in destination.glob('*.access.json'):
        receipt=json.loads(receipt_path.read_text())
        if cell in receipt.get('cells',[]) and receipt.get('source_sha256')==record['sha256']:
            raise ValueError('Final cell already opened; independence cannot be reset')
    code=[Path(__file__),Path(ncr18650b.__file__),Path(__file__).with_name('frozen_aging_validation.py'),Path(__file__).with_name('sources.py')]
    plan=dict(format_version=1,model_id=ncr18650b.MODEL,protocol=model['protocol'],condition=model['condition'],
        scope=model['protocol']+' total fixed-protocol capacity aging; one independent physical cell; no additional calendar term',
        profile_path=str(profile_path),profile_sha256=digest(profile_path),policy_path=str(policy_path),policy_sha256=digest(policy_path),
        source=str(path),source_sha256=record['sha256'],publisher_md5=row['publisher_md5'],final_cells=[cell],
        code={str(p):digest(p) for p in code},output=str(output),
        acceptance=dict(rmse_fraction_max=.03,max_abs_fraction_max=.06,minimum_reference_count=10,
            rationale='Engineering first-pass capacity tolerance: 3 pp RMS and 6 pp maximum, not instrument uncertainty'),
        measurement='Second complete ~1C discharge to2.5V in every RTP25 with exactly two full repeats; retain both and all source test summaries',
        exposure='Accepted positive charge from original reset-aware counters / original3.25Ah, relative to first capacity reference',
        initialization='Only first measured reference capacity normalizes C0; no subsequent measured capacity feeds prediction',
        scoring='All qualifying RTP25 references; no tail cut, time shift, cell-specific rate or refit',
        after_opening='Frozen validation only; subsequent tuning against this outcome spends its independence',
        created_at=datetime.now(timezone.utc).isoformat())
    destination.mkdir(parents=True,exist_ok=True);path=destination/(content_hash(plan)+'.json')
    with path.open('x') as f:json.dump(plan,f,indent=2);f.write('\n')
    return path


def execute(plan_path):
    plan=verify(plan_path);output=Path(plan['output']);output.mkdir(parents=True,exist_ok=False)
    save(output/'plan.json',plan)
    snapshot=Path(plan['profile_path']).read_bytes()
    (output/'frozen-profile.json').write_bytes(snapshot)
    if digest(output/'frozen-profile.json')!=plan['profile_sha256']:raise ValueError('Frozen profile changed before decoding')
    m=json.loads(snapshot)['parameters']
    archive=output/'frozen-source';archive.mkdir()
    for path,expected in plan['code'].items():
        target=archive/Path(path).name;target.write_bytes(Path(path).read_bytes())
        if digest(target)!=expected:raise ValueError('Code changed before decoding')
    receipt=dict(plan=str(plan_path),source_sha256=plan['source_sha256'],profile_sha256=plan['profile_sha256'],
        cells=plan['final_cells'],opened_at=datetime.now(timezone.utc).isoformat(),interpretation='Final cell becomes exposed now, even if decoding fails')
    with plan_path.with_suffix('.access.json').open('x') as f:json.dump(receipt,f,indent=2);f.write('\n')
    save(output/'observation-access.json',receipt)
    cell=plan['final_cells'][0]
    case=ncr18650b._extract_verified_path(Path(plan['source']),cell,'final_validation')
    save(output/(cell+'.json'),case)
    if case['protocol']!=plan.get('protocol','L03') or ('condition' in plan and case['condition']!=plan['condition']):
        raise ValueError('Final file not the predeclared physical protocol')
    refs=case['references']
    q=np.array([r['positive_nominal_charges'] for r in refs]);measured=np.array([r['capacity_ah'] for r in refs])
    predicted=measured[0]*np.exp(-m['a']*(q/1000)**m['power']);error=(predicted-measured)/measured[0]
    rmse=float(np.sqrt(np.mean(error**2)));maximum=float(np.max(abs(error)));limits=plan['acceptance']
    unchanged=digest(Path(plan['profile_path']))==plan['profile_sha256']
    gates=dict(rmse=rmse<=limits['rmse_fraction_max'],maximum=maximum<=limits['max_abs_fraction_max'],references=len(refs)>=limits['minimum_reference_count'],parameters_unchanged=unchanged)
    report=dict(accepted=all(gates.values()),gates=gates,scope=plan['scope'],cell=cell,rmse_fraction=rmse,max_abs_fraction=maximum,
        bias_fraction=float(np.mean(error)),reference_count=len(refs),elapsed_days=float(refs[-1]['days']),nominal_charges=float(q[-1]),
        initial_capacity_ah=float(measured[0]),final_measured_capacity_ah=float(measured[-1]),final_predicted_capacity_ah=float(predicted[-1]),
        plan=str(plan_path),parameters_unchanged=unchanged,native_installed=False,
        full_electrothermal_validation=False)
    save(output/'report.json',report)
    save(output/'status.json',dict(kind='cycle_aging',model=ncr18650b.MODEL,run=output.name,
        x_axis_label='Accepted positive charge / original 3.25 Ah',
        status='frozen validation passed' if report['accepted'] else 'frozen validation failed',stage=plan['scope'],
        holdout='One previously untouched physical cell opened against frozen parameters',
        assessment='Positive Ah /3.25Ah exposure; not raw microcycle count. No independent calendar term added.',
        cases=[dict(id=cell,split='Final physical cell',cycle_count=q.tolist(),measured_capacity_ah=measured.tolist(),predicted_capacity_ah=predicted.tolist(),rmse_fraction=rmse)]))
    print(json.dumps(report,indent=2),flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    a=sub.add_parser('prepare')
    for name in ('profile','source','policy','destination','output'):a.add_argument(name,type=Path)
    a.add_argument('--cell',default='2_011')
    b=sub.add_parser('execute');b.add_argument('plan',type=Path)
    a=p.parse_args()
    if a.action=='prepare':print(prepare(a.profile,a.source,a.policy,a.destination,a.output,a.cell))
    else:execute(a.plan)
