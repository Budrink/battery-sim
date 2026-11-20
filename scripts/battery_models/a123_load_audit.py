"""Measure actual A123 WLTP input exposure from verified original CSV blocks.

TABLE steps and the publisher's Cnt field identify drive cycles. Rest, SOC
rebalancing and missing file intervals are not silently counted as drive load.
This is input qualification, not a capacity/SOC fit or a full lifetime ledger.
"""
import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .sources import digest,save
from .a123_clock import canonicalize,seconds


def measure(stream,current_rule='right_hold',canonical_order=False):
    if current_rule not in ('right_hold','linear'):raise ValueError('Unknown source current rule')
    text=io.TextIOWrapper(stream,encoding='utf-8-sig')
    for line in text:
        if line.startswith('Time Stamp,Step,Status,'):break
    else:raise ValueError('Missing original cycler header')
    header=next(csv.reader([line]));reader=csv.DictReader(text,fieldnames=header)
    next(reader)  # publisher units, not a measurement
    clock_audit={'enabled':False}
    if canonical_order:
        reader,clock_audit=canonicalize([r for r in reader if r.get('Prog Time')])
        clock_audit['enabled']=True
    rows=[];messages=[]
    for r in reader:
        if not r.get('Prog Time'):continue
        clock=seconds(r['Prog Time'])
        if r['Status'] in ('MSG','ERR'):
            messages.append(dict(program_time_s=clock,wall_timestamp=r['Time Stamp'],status=r['Status'],message=r['Voltage']))
            # A nonmeasurement barrier prevents integration across a stop or
            # restart. These sentinel values are never included in TABLE sums.
            rows.append((clock,0.,False,-1.,0.,0.));continue
        rows.append((clock,float(r['Current']),r['Status']=='TABLE',float(r['Cnt']),float(r['Temperature']),float(r['Capacity'])))
    a=np.asarray(rows,dtype=float);t,i,table,counter,temp,charge=a.T;table=table.astype(bool);dt=np.diff(t)
    if not np.isfinite(a).all():raise ValueError('Invalid original source value')
    same=table[:-1]&table[1:]&(counter[:-1]==counter[1:])
    valid=same&(dt>0)&(dt<=3.)
    left=i[:-1][valid];right=i[1:][valid];duration=dt[valid]
    if not table.any():
        return dict(rows=len(t),classification='auxiliary_only',drive_cycles=0,clock_audit=clock_audit,
                    nonmeasurement_messages=messages,
                    limits='No TABLE steps; filename alone does not imply a WLTP drive block')
    if not len(duration):raise ValueError('No connected WLTP intervals')
    pos=duration*(np.maximum(left,0)+np.maximum(right,0))/2
    cross=left*right<0
    pos[cross]=duration[cross]*np.maximum(left[cross],right[cross])**2/(2*abs(right[cross]-left[cross]))
    signed=duration*(left+right)/2
    i2=duration*(left*left+left*right+right*right)/3
    counter_agreement={}
    for name,mean_i in [('left_hold',left),('right_hold',right),('linear',(left+right)/2)]:
        error=duration*mean_i/3600-np.diff(charge)[valid]
        counter_agreement[name]=dict(rmse_ah=float(np.sqrt(np.mean(error*error))),signed_discrepancy_ah=float(error.sum()))
    if current_rule=='right_hold':
        pos=duration*np.maximum(right,0);signed=duration*right;i2=duration*right*right
    cycles=np.unique(counter[table]);n=len(cycles)
    return dict(rows=len(t),drive_cycles=n,counter_min=float(cycles[0]),counter_max=float(cycles[-1]),
        current_rule=current_rule,input_counter_agreement=counter_agreement,clock_audit=clock_audit,
        nonmeasurement_messages=messages,
        backward_clock_intervals=int(np.sum(dt<0)),backward_clock_seconds=float(-dt[dt<0].sum()),
        source_clock_span_s=float(t[-1]-t[0]),observed_table_seconds=float(duration.sum()),
        current_rms_a=float(np.sqrt(i2.sum()/duration.sum())),positive_ah=float(pos.sum()/3600),
        negative_magnitude_ah=float((pos-signed).sum()/3600),absolute_ah=float((2*pos-signed).sum()/3600),
        positive_ah_per_drive=float(pos.sum()/3600/n),absolute_ah_per_drive=float((2*pos-signed).sum()/3600/n),
        table_temperature_range_c=[float(temp[table].min()),float(temp[table].max())],
        missing_table_intervals=int(np.sum(same&(dt>3.))),missing_table_interval_seconds=float(dt[same&(dt>3.)].sum()),
        unscored_non_table_or_boundary_seconds=float(dt[(~valid)&(dt>0)].sum()),
        current_squared_integral_a2s=float(i2.sum()),
        limits='Only logged same-counter TABLE intervals with dt<=3s; omitted starts, boundary rows and gaps disclosed; no fabricated interpolation across rebalancing/pauses')


def audit(root,policy_path,cell,block,output,canonical_order=False):
    policy=json.loads(policy_path.read_text())
    if policy['model_id']!='a123-anr26650m1-b' or cell not in policy['fit']:
        raise ValueError('Only identified fit physical cells allowed')
    manifest=json.loads((root/'source-manifest.json').read_text())
    row=next(r for r in manifest['files'] if Path(r['path']).name.endswith(cell+'.zip'))
    path=root/row['path']
    if row['status']!='verified' or digest(path)!=row['sha256']:raise ValueError('Unverified original archive')
    output.mkdir(parents=True,exist_ok=False);(output/'source.py').write_text(Path(__file__).read_text())
    clock_source=Path(__file__).with_name('a123_clock.py')
    (output/'clock_source.py').write_text(clock_source.read_text())
    reports={}
    prefix=cell+('/Cycle '+str(block)+'/' if block is not None else '/')
    with ZipFile(path) as z:
        names=[n for n in z.namelist() if n.startswith(prefix) and n.endswith('.csv') and 'WLTP' in Path(n).name]
        if not names:raise ValueError('No original WLTP CSV for declared block')
        for name in sorted(names):
            try:
                with z.open(name) as stream:reports[name]=measure(stream,canonical_order=canonical_order)
            except ValueError as error:
                reports[name]=dict(error=str(error),qualified=False)
            reports[name]['source_crc32']=z.getinfo(name).CRC
            save(output/'progress.json',dict(completed_files=len(reports),expected_files=len(names),cases=reports))
            print(name,{k:v for k,v in reports[name].items() if k in ('drive_cycles','current_rms_a','positive_ah_per_drive','absolute_ah_per_drive','error')},flush=True)
    save(output/'report.json',dict(model_id=policy['model_id'],cell=cell,cycle_block=block,cases=reports,
        source=str(path),source_sha256=row['sha256'],policy=str(policy_path),policy_sha256=digest(policy_path),final_validation_opened=False,
        qualification='Input exposure audit only; auxiliary characterization and SOC-reset heat/charge not included',
        current_rule='Fixed right_hold selected using original 95k first training block counter agreement; all three rules reported. Not a universal cell law.',
        all_files_decoded=all('error' not in r for r in reports.values()),
        canonical_order=canonical_order,clock_code_sha256=digest(clock_source),
        counter='Source Cnt values within TABLE identify actual WLTP cycles; target lifetime labels not used as exposure'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('policy',type=Path);p.add_argument('cell');p.add_argument('output',type=Path)
    p.add_argument('--block',type=int,help='Publisher Cycle folder; default audits all blocks')
    p.add_argument('--canonical-order',action='store_true',help='Deduplicate exact rows and repair local order only when both source clocks agree')
    a=p.parse_args();audit(a.source,a.policy,a.cell,a.block,a.output,a.canonical_order)
