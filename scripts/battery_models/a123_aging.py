"""Prepare authorized A123 capacity histories with explicit identity evidence."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET

import numpy as np

from .sources import digest, save

NS = {'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
COLUMNS = {'95k km case':'E', '206k km case':'F', '300k km case':'G'}


def extract(path, policy, names):
    if not names or any(n not in policy['fit']+policy['development_check'] for n in names):
        raise ValueError('Final physical cell is sealed')
    if any(n not in COLUMNS for n in names):
        raise ValueError('Unknown physical specimen')
    selected = {'C'} | {COLUMNS[n] for n in names}
    cases = {n:[] for n in names}
    with ZipFile(path) as z:
        strings = [''.join(x.itertext()) for x in ET.fromstring(z.read('xl/sharedStrings.xml'))]
        links = {r.attrib['Id']:r.attrib['Target'] for r in ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))}
        sheets = ET.fromstring(z.read('xl/workbook.xml')).find('s:sheets',NS)
        sheet = next(s for s in sheets if s.attrib['name']=='Capacity')
        target = links[sheet.attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id']]
        with z.open('xl/'+target) as stream:
            header_checked = False
            for _,el in ET.iterparse(stream,events=['end']):
                if el.tag != '{'+NS['s']+'}row':continue
                row = int(el.attrib['r']);values={}
                if row>=27:
                    for c in el.findall('s:c',NS):
                        col=''.join(x for x in c.attrib['r'] if x.isalpha())
                        if col not in selected:continue
                        v=c.find('s:v',NS)
                        if v is None:continue
                        if row==27 and c.attrib.get('t')=='s':values[col]=strings[int(v.text)]
                        elif row>27 and c.attrib.get('t','n')=='n':values[col]=float(v.text)
                if row==27:
                    expected={'C':'Cycles',**{COLUMNS[n]:n.split()[0] for n in names}}
                    if values != expected:raise ValueError('Capacity worksheet headers changed')
                    header_checked=True
                elif row>27 and values:
                    if not header_checked:raise ValueError('Missing identity header')
                    for n in names:
                        col=COLUMNS[n]
                        if col in values:
                            if 'C' not in values:raise ValueError('Missing cycle clock')
                            cases[n].append((values['C'],values[col],row))
                el.clear()
    result=[]
    for name,rows in cases.items():
        a=np.asarray(rows)
        if len(a)<5 or not np.isfinite(a).all() or a[0,0]!=0 or np.any(np.diff(a[:,0])<=0) or np.any(a[:,1]<=0):
            raise ValueError('Invalid physical-cell capacity history')
        result.append(dict(id=name,split='fit' if name in policy['fit'] else 'development_check',
            wltp_repetitions=a[:,0].tolist(),capacity_ah=a[:,1].tolist(),source_rows=a[:,2].astype(int).tolist()))
    return result


def prepare(source,policy_path,output):
    policy=json.loads(policy_path.read_text())
    if policy.get('dataset')!='Borealis 10.5683/SP3/23MFNE':raise ValueError('Wrong dataset split')
    identity=Path(policy['identity_evidence'])
    if policy.get('model_id')!='a123-anr26650m1-b' or digest(identity)!=policy['identity_sha256']:
        raise ValueError('Exact experimental-cell identity evidence required')
    manifest=json.loads((source/'source-manifest.json').read_text())
    entry=next(f for f in manifest['files'] if f['path'].endswith('.xlsx'))
    path=source/entry['path']
    if entry['status']!='verified' or digest(path)!=entry['sha256']:raise ValueError('Unverified original workbook')
    output.mkdir(parents=True,exist_ok=False)
    (output/'source.py').write_text(Path(__file__).read_text())
    cases=extract(path,policy,policy['fit'])
    save(output/'observations.json',dict(dataset=policy['dataset'],model_id=policy['model_id'],
        confirmed_family='A123 2.5Ah LFP cylindrical cell',product_identity='ANR26650M1-B; explicit experimental-cell statement',
        identity_evidence=str(identity),identity_sha256=digest(identity),
        source=str(path),source_sha256=entry['sha256'],policy=str(policy_path),policy_sha256=digest(policy_path),
        final_validation_opened=False,cases=cases,
        exposure='Publisher WLTP repetition count; different power waveform per cell; includes intervening characterization and SOC resets',
        limitations=['Not an EFC, current-throughput or universal aging coefficient',
                    'No temperature/time scaling or target-based tail exclusion',
                    'No curve indexed by target lifetime may be transferred to final206k without a physical input law']))
    print(json.dumps({c['id']:dict(references=len(c['capacity_ah']),initial_ah=c['capacity_ah'][0],last_ah=c['capacity_ah'][-1],
                                 wltp_repetitions=c['wltp_repetitions'][-1]) for c in cases},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source','policy','output'):parser.add_argument(name,type=Path)
    args=parser.parse_args();prepare(args.source,args.policy,args.output)
