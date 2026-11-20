"""Check whether publisher's separate dis5_10p logs close PF HPPC gaps.

Calendar timestamps align two independently logged files, never measured
voltages. Integer-second timestamp precision remains an explicit uncertainty.
No source is re-sorted or silently interpolated in this diagnostic.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from .sources import save, digest
from .splits import Policy


def timestamp(value):
    for fmt in ('%m/%d/%Y %I:%M:%S %p', '%m/%d/%Y'):
        try:
            # UTC is an arithmetic reference, not a claim about source timezone.
            return datetime.strptime(value, fmt).replace(tzinfo=timezone.utc).timestamp()
        except ValueError:
            pass
    raise ValueError('Unsupported publisher timestamp '+repr(value))


def run(profile_path, output):
    output.mkdir(parents=True, exist_ok=False)
    (output/'source.py').write_bytes(Path(__file__).read_bytes())
    wrapper=json.loads(profile_path.read_text()); profile=wrapper['parameters']
    policy=Policy(Path(profile['split_policy']['path']),Path(profile['source']),wrapper['model_id'])
    save(output/'plan.json',dict(prior=str(profile_path),sha256=digest(profile_path),
        alignment='Median(calendar timestamp - original file time); no voltage alignment',
        phase='Input-only gap audit, dis5_10p now exposed development input; no fit or final access',
        timestamps='Integer seconds, date-only rows mean midnight; timezone arbitrary common arithmetic reference'))
    report={}
    for group,model in profile['temperature_groups'].items():
        pulse=Path(model['source']); choices=list(pulse.parent.glob('*dis5*'))
        if len(choices)!=1:raise ValueError('Ambiguous companion file')
        raw=[];sources=[]
        for path in (pulse,choices[0]):
            policy.allow_calibration_read(path)
            a=loadmat(path,simplify_cells=True)['meas'];t=np.asarray(a['Time'])
            if np.any(np.diff(t)<0):raise ValueError('Backward source clock')
            clock=np.array([timestamp(x) for x in a['TimeStamp']])
            offset=float(np.median(clock-t));raw.append((a,t+offset))
            sources.append(dict(path=str(path),sha256=digest(path),clock_offset_s=offset,
                                clock_scatter_s=float(np.ptp(clock-t))))
        a,t=raw[0];b,u=raw[1];gaps=[]
        for k in np.flatnonzero(np.diff(t)>120):
            ids=np.flatnonzero((u>t[k])&(u<t[k+1]))
            tt=np.r_[t[k],u[ids],t[k+1]];ii=np.r_[a['Current'][k],b['Current'][ids],a['Current'][k+1]]
            ah=float(a['Ah'][k+1]-a['Ah'][k]);right=float(np.sum(np.diff(tt)*ii[1:])/3600)
            linear=float(np.trapz(ii,tt)/3600)
            gaps.append(dict(start_s=float(a['Time'][k]),gap_s=float(t[k+1]-t[k]),
                additional_rows=len(ids),max_remaining_step_s=float(np.diff(tt).max()),
                measured_ah=ah,right_ah=right,linear_ah=linear,right_error_ah=right-ah))
        report[group]=dict(sources=sources,gaps=gaps,
            max_gap_charge_error_ah=max(abs(x['right_error_ah']) for x in gaps))
        save(output/'report.json',report)
        print(group,'clock scatter',[round(r['clock_scatter_s'],3) for r in sources],
              'missing rows',[r['additional_rows'] for r in gaps],
              'max charge error Ah',report[group]['max_gap_charge_error_ah'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('profile',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();run(a.profile,a.output)
