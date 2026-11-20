"""Lossless two-column binary index of full KIT bath logs, bounded memory.

Raw CSV files remain untouched. No time binning, temperature smoothing, or
decimation. Nonfinite source temperatures are counted explicitly.
"""
import argparse
from array import array
import hashlib
import json
from pathlib import Path


def index(source, output):
    output.mkdir(parents=True,exist_ok=False)
    for temp,member in ((25,'pool_log_T00_P2.csv'),(40,'pool_log_T00_P3.csv')):
        path=source/member
        digest=hashlib.sha256();buffer=array('d');count=0;excluded=0;previous=None;max_gap=0.
        destination=output/f'{temp}.f64'
        with path.open('rb') as raw,destination.open('xb') as out:
            header=raw.readline();digest.update(header)
            cols=header.decode().strip().split(';')
            ti,vi=cols.index('timestamp'),cols.index('t_pool_meas_degC')
            import math
            for line in raw:
                digest.update(line)
                fields=line.split(b';',max(ti,vi)+1)
                t,v=float(fields[ti]),float(fields[vi])
                if not math.isfinite(t) or not math.isfinite(v):
                    excluded+=1;continue
                if previous is not None:
                    if t<=previous:
                        raise ValueError('Non-increasing bath clock: '+str(path))
                    max_gap=max(max_gap,t-previous)
                buffer.extend((t,v));previous=t;count+=1
                if len(buffer)>=200000:
                    buffer.tofile(out);buffer=array('d')
            buffer.tofile(out)
        record=dict(source=str(path),source_sha256=digest.hexdigest(),rows=count,nonfinite_rows=excluded,
                    max_gap_s=max_gap,dtype='float64 native endian',columns=['timestamp_unix_s','bath_c'],
                    output=str(destination),decimation=False)
        (output/f'{temp}.json').write_text(json.dumps(record,indent=2)+'\n')
        print(temp,record,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();index(a.source,a.output)
