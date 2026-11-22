"""Audit capacity-cutoff polarization on already exposed NCR cells only."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from .sources import save,digest
from .state_aging_pair import BASE


def run(output):
    output.mkdir(parents=True,exist_ok=False)
    policy=json.loads(Path('data/model-registry/splits/panasonic-ncr18650b-vvirtual-v1-v1.json').read_text())
    rows=[]
    for cell in ('2_079','2_081'):
        declared=next(r for r in policy['files'] if r['physical_cell']==cell)
        if declared['role']=='final_validation':raise ValueError('Sealed cell')
        source=BASE/'L224'/'sources'/(cell+'.json');data=json.loads(source.read_text())
        raw=Path(data['source'])
        if digest(raw)!=data['source_sha256']:raise ValueError('Raw source changed')
        tests={t['test']:t for t in data['tests']}
        with h5py.File(raw,'r') as f:
            for ref in (data['references'][0],data['references'][-1]):
                test=tests[ref['test']];repeat=test['capacity_repeats'][1]
                g=f['tests'][f"test_{ref['test']:04}"]
                t=g['test_time'][:].astype(float);v=g['voltage'][:].astype(float);i=g['current'][:].astype(float)
                first=int(np.searchsorted(t,repeat['start_s']));last=int(np.searchsorted(t,repeat['end_s']))
                assert abs(t[first]-repeat['start_s'])<1e-8 and abs(t[last]-repeat['end_s'])<1e-8
                row=dict(cell=cell,test=ref['test'],day=ref['absolute_day']-data['references'][0]['absolute_day'],
                    capacity_ah=ref['capacity_ah'],current_a=float(np.median(i[first:last+1])),
                    start_loaded_v=float(v[first]),cutoff_v=float(v[last]),source_sha256=data['source_sha256'])
                if first>0 and abs(i[first-1])<.01:
                    row.update(preload_v=float(v[first-1]),onset_sample_interval_s=float(t[first]-t[first-1]),
                               apparent_onset_resistance_ohm=float((v[first]-v[first-1])/(i[first]-i[first-1])))
                end=last+1
                while end<len(t) and abs(i[end])<.01:end+=1
                if end>last+1:
                    rest_t=t[last+1:end]-t[last];rest_v=v[last+1:end]
                    row.update(first_rest_delay_s=float(rest_t[0]),first_rest_v=float(rest_v[0]),
                        available_rest_s=float(rest_t[-1]),rebound={str(seconds):float(np.interp(seconds,rest_t,rest_v)-v[last]) if rest_t[0]<=seconds<=rest_t[-1] else None for seconds in (1,10,60,300)})
                rows.append(row);print(json.dumps(row),flush=True)
    save(output/'report.json',dict(rows=rows,scope='Already exposed L224 development diagnosis; no final files opened',
        interpretation='Loaded voltage and subsequent rest only. Finite sample intervals include polarization; these are not isolated ohmic resistance or equilibrium OCV measurements. No conclusion that all capacity loss is reversible.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);run(p.parse_args().output)
