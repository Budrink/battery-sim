"""Extract bounded, unmodified CSV prefixes from verified KIT log archives.

The input archive stays intact. Stop decompression after the requested time
window; do not materialize hundreds of GB of full trajectories. Prefixes are
source extracts, not thermal boundary approximations.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess


def members(archive):
    listing=subprocess.check_output(['7z','l','-slt',str(archive)],text=True)
    return [line[7:] for line in listing.split('----------\n',1)[1].splitlines()
            if line.startswith('Path = ') and line.endswith('.csv')]


def extract(archive, member, destination, days):
    start=None;count=0;last=None;stopped=False
    with destination.open('x') as output, destination.with_suffix('.7z.log').open('w') as log:
        p=subprocess.Popen(['7z','x','-so','-mmt=1',str(archive),member],stdout=subprocess.PIPE,stderr=log)
        try:
            with io.TextIOWrapper(p.stdout,encoding='utf-8-sig') as stream:
                header=stream.readline();columns=next(csv.reader([header],delimiter=';'))
                time_column=next((key for key in ['timestamp_s','timestamp'] if key in columns),None)
                if time_column is None:raise ValueError(f'Unknown time column: {columns}')
                index=columns.index(time_column);output.write(header)
                for line in stream:
                    row=next(csv.reader([line],delimiter=';'));timestamp=float(row[index])
                    if start is None:start=timestamp
                    if timestamp-start>days*86400:
                        stopped=True;p.kill();break
                    output.write(line);count+=1;last=timestamp
        finally:
            if p.poll() is None:p.kill()
            p.wait(timeout=30)
    if not stopped and p.returncode!=0:raise RuntimeError(f'7z failed: {member}, {p.returncode}')
    return dict(archive=str(archive),member=member,output=str(destination),rows=count,
                first_timestamp_s=start,last_timestamp_s=last,prefix_days=days,
                time_column=time_column,
                intentionally_stopped_after_window=stopped,
                sha256=hashlib.sha256(destination.read_bytes()).hexdigest())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--contains',required=True);p.add_argument('--days',type=float,default=4.)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    selected=[m for m in members(a.archive) if a.contains in m]
    if len(selected)!=1:raise ValueError(f'Expected one member, got {selected}')
    member=selected[0];destination=a.output/Path(member).name
    record=extract(a.archive,member,destination,a.days)
    destination.with_suffix('.source.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))
