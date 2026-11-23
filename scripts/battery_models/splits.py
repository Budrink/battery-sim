"""Immutable whole-experiment split, fixed before fitting or scoring.

Raw file download/checksum is not access to validation outcomes. Calibration
entry points must refuse final_validation files. A separate, frozen-model
validation run is required later; looking at it spends that lockbox.
"""
import argparse
import json
from pathlib import Path
import re
from .sources import digest


def freeze(source, output, model_id, seen_reports=()):
    if output.exists():
        raise FileExistsError(output)
    manifest=json.loads((source/'source-manifest.json').read_text())
    seen=set()
    for path in seen_reports:
        for folder, rows in json.loads(path.read_text()).items():
            seen.update('raw/'+folder+'/'+filename for filename in rows)
    rows=[]
    for entry in manifest['files']:
        path=entry['path']
        if not path.lower().endswith('.mat'):
            continue
        lower=path.lower()
        charge=re.search(r'charge\s*([0-9]+)',lower)
        reserved=('pauscycl' in lower or (charge is not None and int(charge[1])>=11))
        if model_id!='lg-inr18650hg2':
            reserved |= ('mixed7' in lower or 'mixed8' in lower or 'la92' in lower)
        if path in seen:
            role='development_check'
        elif reserved:
            role='final_validation'
        elif 'hppc' in lower or 'c20' in lower or charge:
            role='fit'
        else:
            role='development_check'
        rows.append(dict(path=path,role=role,sha256=entry['metadata']['content_details']['sha256_hash'],
                         previously_scored=path in seen))
    # Already-scored HPPC remains training, never a final validation case.
    for row in rows:
        if 'hppc' in row['path'].lower() or 'c20' in row['path'].lower():
            row['role']='fit'
    if not any(row['role']=='final_validation' for row in rows):
        raise ValueError('No untouched validation protocols found')
    value=dict(format_version=1,model_id=model_id,dataset=manifest['dataset'],version=manifest['version'],
        unit='whole physical test, including all its rows; MAT/CSV duplicates are the same experiment',
        selection='Protocol-name rule fixed before new fitting; no target residual selection',
        prior_exposure_reports=[dict(path=str(p),sha256=digest(p)) for p in seen_reports],
        limitations=['A single-cell source gives protocol validation, not independent-cell validation',
                    'After looking at final scores, tuning makes those scores development evidence'],
        files=rows,counts={role:sum(r['role']==role for r in rows) for role in ('fit','development_check','final_validation')})
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as stream:
        json.dump(value,stream,indent=2);stream.write('\n')
    return value


class Policy:
    def __init__(self,path,source,model_id):
        self.path=path;self.source=source
        self.document=json.loads(path.read_text())
        if self.document['model_id']!=model_id:
            raise ValueError('Split belongs to a different model')
        self.rows={r['path']:r for r in self.document['files']}

    def role(self,path):
        key=str(path.relative_to(self.source))
        if key not in self.rows:
            raise ValueError('Unregistered test: '+key)
        return self.rows[key]['role']

    def allow_calibration_read(self,path):
        if self.role(path)=='final_validation':
            raise ValueError('Final validation is sealed: '+str(path))
        row=self.rows[str(path.relative_to(self.source))]
        if digest(path)!=row['sha256']:
            raise ValueError('Split source hash changed')

    def allow_final_validation_read(self,path):
        """Open a sealed final_validation file for a frozen-model evaluation only.

        Looking at these scores spends the independence of this lockbox: any later
        parameter retuning makes the same scores development evidence.
        """
        if self.role(path)!='final_validation':
            raise ValueError('Not a sealed final_validation file: '+str(path))
        row=self.rows[str(path.relative_to(self.source))]
        if digest(path)!=row['sha256']:
            raise ValueError('Split source hash changed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--model-id',required=True);p.add_argument('--seen-report',type=Path,action='append',default=[])
    a=p.parse_args();print(freeze(a.source,a.output,a.model_id,a.seen_report)['counts'])
