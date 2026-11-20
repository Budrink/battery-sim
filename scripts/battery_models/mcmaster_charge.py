"""Declared CSV charge-step starts and resolved CC/CV input, no SOC correction."""
import csv
from itertools import groupby
from pathlib import Path
import re
import numpy as np
from .turnigy import elapsed_seconds
from .sources import digest


def read_charge(mat_path,manifest,max_step_s=1.):
    name=re.sub(r'_(?:n|-)?\d+degC_.*$','',mat_path.stem.split(' ',1)[1])+'.csv'
    path=mat_path.with_name(name);root=Path(manifest['root'])
    entry=next(r for r in manifest['files'] if r['path']==str(path.relative_to(root)))
    expected=entry['metadata']['content_details']['sha256_hash']
    if digest(path)!=expected:raise ValueError('Original charge CSV checksum changed')
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            if line.startswith('Time Stamp,'):
                header=next(csv.reader([line]));next(stream)
                rows=[dict(zip(header,r)) for r in csv.reader(stream) if r and r[0]];break
        else:raise ValueError('Charge CSV header missing')
    points=[];declared=[]
    for (procedure,step,status),group in groupby(rows,lambda r:(r['Procedure'],r['Step'],r['Status'])):
        section=list(group)
        if status not in ('CHA','PAU'):raise ValueError('Charge CSV contains another program phase')
        first=section[0];t=elapsed_seconds(first['Prog Time']);elapsed=elapsed_seconds(first['Step Time']);start=t-elapsed
        if points and start<points[-1][0]-.02:raise ValueError('Overlapping declared source phases')
        if points and start>=points[-1][0]:
            old=points[-1];points.append((start,old[1],old[2],old[3],old[4]))
        current=float(first['Current']) if status=='CHA' else 0.
        if status=='CHA' and (not 0<current<20 or elapsed>120 or float(first['Voltage'])>=4.2):
            raise ValueError('Initial charge segment is not a bounded declared constant-current step')
        if points and start>=points[-1][0]:
            old=points[-1];points.append((start,current,old[2],old[3],old[4]))
        declared.append(dict(procedure=procedure,step=step,status=status,start_program_s=start,first_elapsed_s=elapsed))
        for r in section:
            point=(elapsed_seconds(r['Prog Time']),float(r['Current']),float(r['Voltage']),float(r['Temperature']),float(r['Capacity']))
            if not points or point!=points[-1]:points.append(point)
    raw=np.array(points);t=raw[:,0]
    if np.any(np.diff(t)<0):raise ValueError('Charge CSV clock goes backwards')
    # Piecewise linear within each declared phase, instantaneous switch at its
    # recorded step start. Refine only input, retain every original timestamp.
    result=[raw[0]]
    for left,right in zip(raw[:-1],raw[1:]):
        n=max(1,int(np.ceil((right[0]-left[0])/max_step_s)))
        result.extend(left+(right-left)*f/n for f in range(1,n+1))
    a=np.array(result);time=a[:,0]-a[0,0];i=a[:,1]
    q=np.r_[0.,np.cumsum(np.diff(time)*i[1:])/3600]
    error=float(max(abs(q-(a[:,4]-a[0,4]))))
    # Capacity within CV is curved too: compare the actual source rows only.
    ids=np.searchsorted(time,t-t[0],side='right')-1
    error=float(max(abs(q[ids]-(raw[:,4]-raw[0,4]))))
    return dict(time=time,current=i,voltage=a[:,2],temperature_c=a[:,3],ah=q,
        source=str(path),source_sha256=expected,declared_steps=declared,
        counter_max_error_ah=error,max_input_step_s=max_step_s,
        original_rows=len(rows),original_program_start_s=float(t[0]))
