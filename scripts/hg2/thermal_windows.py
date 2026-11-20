"""Extend preselected thermal starts to full days using original input clocks."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .thermal_calibrate import read_columns
from .thermal_series import EPOCH, digest


def extend(source, output, hours):
    output.mkdir(parents=True, exist_ok=False)
    policy=json.loads((source/'policy.json').read_text())
    pools={p: read_columns(Path(p), ['timestamp','t_pool_meas_degC'])[0] for p in policy['pool_sources']}
    for c in policy['cases']:
        path=next(Path(p) for p in c['inputs'] if 'cell_log_age_' in p)
        if digest(path) != c['inputs'][str(path)]:
            raise ValueError('Original cell log changed')
        start=c['absolute_start_timestamp_s']-EPOCH
        rows=[]
        with path.open() as stream:
            for r in csv.DictReader(stream,delimiter=';'):
                t=float(r['timestamp_s'])
                if t>start+hours*3600:
                    break
                if t>=start:
                    rows.append([t-start,float(r['i_raw_A']),float(r['t_cell_degC'])+273.15])
        data=np.asarray(rows);pool=pools[c['pool_path']]
        if data[-1,0]<hours*3600-30 or np.max(np.diff(data[:,0]))>90:
            raise ValueError('Discontinuous extended window: '+c['id'])
        absolute=data[:,0]+start+EPOCH
        if absolute[-1]>pool[-1,0]:
            raise ValueError('Bath history ends before window')
        np.savez_compressed(output/(c['id']+'-input.npz'),time_s=data[:,0],current_a=data[:,1],
            measured_k=data[:,2],bath_k=np.interp(absolute,pool[:,0],pool[:,1])+273.15)
    policy.update(window_hours=hours, continued_from=str(source),
                  fit='First hour initialization, hours 1..18 FIT; hours 18..24 temporal check; old cell/condition split retained',
                  limits='Expanded training of original cells; the earlier 4..6h check is now training, not independent validation')
    (output/'policy.json').write_text(json.dumps(policy,indent=2)+'\n')
    (output/'frozen-candidate.json').write_text((source/'frozen-candidate.json').read_text())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('output',type=Path);p.add_argument('--hours',type=float,default=24.)
    a=p.parse_args();extend(a.source,a.output,a.hours)
