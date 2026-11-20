"""Inventory original training archives before interpreting lifetime exposure.

Detect byte-identical copied CSVs and counter coverage. Missing intervals are
reported, never filled using neighboring loads or capacity targets.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

from .sources import digest,save


def member_sha(z,name):
    h=hashlib.sha256()
    with z.open(name) as f:
        while chunk:=f.read(1024*1024):
            h.update(chunk)
    return h.hexdigest()


def missing_ranges(ids,stop):
    result=[]
    for i in range(1,stop+1):
        if i in ids:continue
        if result and result[-1][1]==i-1:result[-1][1]=i
        else:result.append([i,i])
    return result


def run(policy_path,observations_path,audit_paths,output):
    policy=json.loads(policy_path.read_text());obs=json.loads(observations_path.read_text())
    audits=[json.loads(p.read_text()) for p in audit_paths]
    if (set(a['cell'] for a in audits)!=set(policy['fit']) or
            any(a['cell'] in policy['final_validation'] or a['final_validation_opened'] for a in audits)):
        raise ValueError('Only complete set of training archives allowed')
    if {c['id'] for c in obs['cases']}!=set(policy['fit']) or obs['final_validation_opened']:
        raise ValueError('Only training reference endpoints allowed')
    endpoints={c['id']:int(c['wltp_repetitions'][-1]) for c in obs['cases']}
    output.mkdir(parents=True,exist_ok=False)
    (output/'source.py').write_text(Path(__file__).read_text())
    known={};report={}
    # Put 95k first so a copy placed under 300k can be traced to its owner.
    for a in sorted(audits,key=lambda a:a['cell']!='95k km case'):
        path=Path(a['source'])
        if digest(path)!=a['source_sha256']:raise ValueError('Changed original archive')
        cell=a['cell'];tag='95' if cell=='95k km case' else '300'
        covered=set();duplicates=[];foreign=[];ambiguous=[];included=[];seen={}
        with ZipFile(path) as z:
            for name,v in sorted(a['cases'].items()):
                if not v.get('drive_cycles'):continue
                info=z.getinfo(name)
                if info.CRC!=v['source_crc32']:raise ValueError('Audit member CRC mismatch')
                key=(info.CRC,info.file_size)
                evidence=dict(member=name,crc32=info.CRC,bytes=info.file_size)
                match=known.get(key)
                if match:
                    if match['sha256'] is None:
                        if match['archive']==str(path):
                            match['sha256']=member_sha(z,match['member'])
                        else:
                            with ZipFile(match['archive']) as prior:
                                match['sha256']=member_sha(prior,match['member'])
                    h=member_sha(z,name)
                    if h==match['sha256']:
                        duplicates.append(dict(**evidence,identical_to=match))
                        continue
                else:
                    # Hash only when a later duplicate actually needs comparison.
                    known[key]=dict(cell=cell,archive=str(path),member=name,sha256=None)
                foreign_tag=re.search(r'WLTP_?(95|206|300)',Path(name).name)
                if foreign_tag and foreign_tag[1]!=tag:
                    foreign.append(evidence);continue
                start,end=int(v['counter_min']),int(v['counter_max'])
                if end-start+1!=v['drive_cycles']:
                    ambiguous.append(dict(**evidence,reason='Noncontiguous source counters'));continue
                overlap=[i for i in range(start,end+1) if i in seen]
                if overlap:
                    ambiguous.append(dict(**evidence,reason='Overlapping counters in nonidentical files',first_overlap=overlap[0]))
                for i in range(start,end+1):seen[i]=name
                covered.update(range(start,end+1));included.append(evidence)
            mats=[n for n in z.namelist() if n.endswith('.mat') and re.search(r'WLTP_?'+tag,n)]
        report[cell]=dict(reference_endpoint=endpoints[cell],included_csv_files=len(included),
            distinct_logged_drive_ids_within_reference_span=len(covered & set(range(1,endpoints[cell]+1))),
            missing_drive_id_ranges=missing_ranges(covered,endpoints[cell]),
            exact_copied_files=duplicates,foreign_protocol_files=foreign,ambiguous_files=ambiguous,
            original_mat_members=mats,source=str(path),source_sha256=a['source_sha256'],
            qualification='Counter/filename inventory only; mixed or missing blocks prevent claiming a full exposure ledger')
    save(output/'report.json',dict(cases=report,policy=str(policy_path),policy_sha256=digest(policy_path),
        input_audits={str(p):digest(p) for p in audit_paths},observations_sha256=digest(observations_path),
        final_validation_opened=False,full_lifetime_exposure_qualified=False))
    for cell,r in report.items():
        print(cell,{k:r[k] for k in ['included_csv_files','distinct_logged_drive_ids_within_reference_span','missing_drive_id_ranges']},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('policy',type=Path);p.add_argument('observations',type=Path)
    p.add_argument('output',type=Path);p.add_argument('audits',type=Path,nargs='+')
    a=p.parse_args();run(a.policy,a.observations,a.audits,a.output)
