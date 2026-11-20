"""Consume the remaining predeclared unsealed NCR files as acquisition finishes.

All source failures are retained. Only actual HDF protocol labels group cases;
mixed or unrecognized schedules are never forced into a guessed condition.
"""
import argparse
import json
from pathlib import Path
import time
import h5py
from . import ncr18650b as source
from . import ncr18650b_cycling as cycling
from .sources import digest,save


def run(plan_path,output):
    plan=json.loads(plan_path.read_text());policy=Path(plan['split_policy']);root=Path(plan['source'])
    if digest(policy)!=plan['split_sha256']:raise ValueError('Original cell split changed')
    output.mkdir(parents=True,exist_ok=False)
    save(output/'plan.json',plan)
    for name in ('ncr_remaining_campaign.py','ncr18650b.py','ncr18650b_cycling.py'):
        (output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    pending={r['path'] for r in plan['files']};prepared=[];failures=[]
    deadline=time.monotonic()+6*3600
    while pending:
        manifest=json.loads((root/'source-manifest.json').read_text());verified={r['path'] for r in manifest['files'] if r['status']=='verified'}
        for relative in sorted(pending&verified):
            cell=Path(relative).stem;folder=output/'sources'/cell
            try:
                source.prepare(root,policy,folder,[cell],initial_reference_boundary=True)
                prepared.append(str(folder/'manifest.json'))
            except (ValueError,KeyError) as error:
                s=source.Source(root,policy);path=s.checked(cell)
                with h5py.File(path) as f:
                    labels=sorted({r['expname'].decode() for r in f['info'][:]})
                failures.append(dict(cell=cell,error=str(error),source=str(path),source_sha256=digest(path),source_labels=labels))
            pending.remove(relative)
            save(output/'progress.json',dict(prepared=prepared,failures=failures,pending=sorted(pending),final_cells_opened=False))
            print('source',cell,'remaining',len(pending),flush=True)
        if pending:
            if time.monotonic()>deadline:raise TimeoutError('Acquisition pending; progress preserved')
            time.sleep(5)
    # Merge verified derived histories by physical cell. No final data read.
    cases={};protocols=set()
    for file in prepared:
        m=json.loads(Path(file).read_text());protocols.update(r['protocol'] for r in m['cases'])
    for file in sorted(Path('data/calibration').glob('model-ncr*/**/manifest.json')):
        m=json.loads(file.read_text())
        for r in m.get('cases',[]):
            if r.get('protocol') not in protocols or r.get('split') not in ('fit','development_check') or 'derived_sha256' not in r:continue
            p=file.parent/(r['id']+'.json')
            if p.exists() and digest(p)==r['derived_sha256']:cases[r['id']]=(r,p)
    reports={}
    for code in sorted(protocols):
        rows=[v for v in cases.values() if v[0]['protocol']==code]
        if not any(r['split']=='fit' for r,_ in rows):
            reports[code]=dict(status='No training cell; unpaired development retained');continue
        if source.CONDITIONS[code]['kind'] not in ('cycling','cycling_sequence'):
            reports[code]=dict(status='Calendar history retained for calendar component, not cycling');continue
        folder=output/'protocols'/code;series=folder/'series';series.mkdir(parents=True)
        for r,p in rows:(series/p.name).write_bytes(p.read_bytes())
        save(series/'manifest.json',dict(model_id=source.MODEL,cases=[r for r,_ in rows],provenance=[str(p) for _,p in rows]))
        prior=Path('examples/battery-models')/('panasonic-ncr18650b-'+code.lower()+'-aging-v1.json')
        if not prior.exists():prior=Path('examples/battery-models/panasonic-ncr18650b-l03-aging-v1.json')
        cycling.run(series,folder/'fit',code,prior)
        reports[code]=dict(status='All available same-protocol unsealed cells evaluated',profile=str(folder/'fit/frozen-candidate.json'),
            report=str(folder/'fit/report.json'),source_cells=[r['id'] for r,_ in rows])
        save(output/'report.json',reports)
    save(output/'report.json',reports);save(output/'failures.json',failures)
    save(output/'progress.json',dict(status='All requested files assessed',prepared=prepared,failures=failures,pending=[],final_cells_opened=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('plan',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();run(a.plan,a.output)
