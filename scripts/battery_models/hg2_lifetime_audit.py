"""Boundary audit of lifetime thermal errors, with input-defined phase masks.

All-history scores are retained. A second score uses ONLY the source's
REGULAR_OP intervals; phases are never chosen from temperature residuals.
"""
import argparse
import csv
import io
import json
from pathlib import Path
import zipfile
import numpy as np
from .sources import digest,save


def audit(run,output):
    output.mkdir(parents=True,exist_ok=False)
    reports=json.loads((run/'report.json').read_text())
    archive_path=Path('data/experiments/hg2-kit-v2/raw/cell_eocv2.zip')
    schema=Path('data/experiments/hg2-kit-v2/raw/Data Structure v05.3.xlsx')
    answer={}
    with zipfile.ZipFile(archive_path) as z:
        for cid,report in reports.items():
            member='cell_eocv2_'+cid+'.csv'
            with z.open(member) as stream:
                events=list(csv.DictReader(io.TextIOWrapper(stream),delimiter=';'))
            starts=np.array([float(r['timestamp_s'])-float(r['cyc_duration_s']) for r in events])
            ends=np.array([float(r['timestamp_s']) for r in events])
            kinds=np.array([int(r['cyc_condition']) for r in events])
            if np.any(np.diff(ends)<=0):raise ValueError('Unordered EOC events')
            answer[cid]={}
            for tag in report['runs']:
                path=run/(cid+'-'+tag+'.npz')
                with np.load(path) as a:
                    t=a['absolute_timestamp_s'];error=a['sensor_k']-a['measured_k']
                    regular=np.zeros(len(t),dtype=bool);recover=np.zeros(len(t),dtype=bool)
                    for j in np.flatnonzero(kinds==1):
                        left,right=np.searchsorted(t,[starts[j],ends[j]],side='left')
                        regular[left:right]=True
                        if j==0 or kinds[j-1]!=1:
                            left,right=np.searchsorted(t,[starts[j],starts[j]+3600],side='left')
                            recover[left:right]=True
                    mask=regular & ~recover & ~a['uncertain_bath'] & (t>=t[0]+3600)
                    maximum=int(np.argmax(abs(error)))
                    before=int(np.searchsorted(ends,t[maximum],side='right')-1)
                    next_index=min(before+1,len(ends)-1)
                    row=dict(regular_scored_rows=int(mask.sum()),total_rows=len(t),regular_scored_fraction=float(mask.mean()),
                        regular_shell_rmse_k=float(np.sqrt(np.mean(error[mask]**2))),regular_shell_bias_k=float(np.mean(error[mask])),
                        regular_shell_max_abs_k=float(np.max(abs(error[mask]))),
                        all_history_scores=report['runs'][tag],
                        maximum_error=dict(timestamp_s=float(t[maximum]),error_k=float(error[maximum]),inside_regular_interval=bool(regular[maximum]),
                            measured_c=float(a['measured_k'][maximum]-273.15),model_c=float(a['sensor_k'][maximum]-273.15),
                            bath_c=float(a['bath_k'][maximum]-273.15),logged_current_a=float(a['current_a'][maximum]),
                            preceding_event=events[max(0,before)],next_event=events[next_index]))
                    answer[cid][tag]=row
    save(output/'report.json',dict(cases=answer,source_run=str(run),source_report_sha256=digest(run/'report.json'),
        eoc_archive_sha256=digest(archive_path),schema_sha256=digest(schema),code_sha256=digest(Path(__file__)),
        phase_definition='Data Structure v05.3 StateValues cyc_cond_t: 1=REGULAR_OP, 0=OTHER, 2=CHECKUP_RT. Interval end=timestamp, start=end-cyc_duration_s.',
        scoring='All-history scores retained; additional mask selects metadata-defined regular intervals, excluding first hour after nonregular phase and marked bath gaps. No state reset, parameter change, residual threshold or raw data edit.',
        limits='Between EOC intervals actual cell boundary/high-frequency currents may be unresolved; metadata mask alone does not prove why a spike occurred'))
    (output/'source.py').write_text(Path(__file__).read_text())
    print(json.dumps({c:{tag:{k:v for k,v in r.items() if k.startswith('regular_')} for tag,r in runs.items()} for c,runs in answer.items()},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();audit(a.run,a.output)
