"""30T fixed fast-charge protocol aging; final CC2 cell stays unread.

Exposure is the publisher's fast-charge/drive-cycle count, not equivalent full
cycles or charge throughput. Coefficients describe each whole protocol at 25 C.
"""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import least_squares
from .sources import digest, save

MODEL = 'samsung-inr21700-30t'
NS = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
# Frozen from worksheet text headers before numeric target access.
COLUMNS = {
    'CONSTANT CURRENT first cell': ('D', 'E', 'CC'),
    'BOOST CHARGING': ('D', 'F', 'BC'),
    'BOOST CHARGING WITH NEGATIVE PULSES': ('D', 'G', 'BCNP'),
    'BOOST CHARGING WITH REST': ('D', 'H', 'BCR'),
    'CONSTANT CURRENT SECOND CELL': ('Q', 'R', 'CC2'),
    'BOOST CHARGING WITH NEGATIVE PULSES 1s PERIOD': ('X', 'Y', 'BCNP_1s'),
}


def allowed(policy, names):
    if policy.get('model_id') != MODEL:
        raise ValueError('Wrong aging cell model')
    groups = [policy[k] for k in ('fit', 'development_check', 'final_validation')]
    all_names = sum(groups, [])
    if len(all_names) != len(set(all_names)) or set(all_names) != set(COLUMNS):
        raise ValueError('Invalid whole-cell split')
    if any(n not in groups[0]+groups[1] for n in names):
        raise ValueError('Final validation cell is sealed')
    return {col for n in names for col in COLUMNS[n][:2]}


def rows(stream, columns):
    """Decode only authorized numeric columns, including formula cached values."""
    for _, el in ET.iterparse(stream, events=['end']):
        if el.tag != '{'+NS['s']+'}row':
            continue
        number = int(el.attrib['r'])
        if number >= 38:
            values = {}
            for c in el.findall('s:c', NS):
                col = ''.join(x for x in c.attrib['r'] if x.isalpha())
                if col not in columns:
                    continue
                v = c.find('s:v', NS)
                if v is not None and c.attrib.get('t', 'n') == 'n':
                    values[col] = float(v.text)
            if values:
                yield number, values
        el.clear()


def extract(path, policy, names):
    columns = allowed(policy, names)  # gate before opening the archive
    return _read_columns(path, names, columns)


def _read_columns(path, names, columns):
    """Internal decoder; callers must gate training or record frozen validation."""
    result = {n: [] for n in names}
    with ZipFile(path) as z:
        strings = [''.join(x.itertext()) for x in ET.fromstring(z.read('xl/sharedStrings.xml'))]
        links = {r.attrib['Id']: r.attrib['Target'] for r in ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))}
        sheets = ET.fromstring(z.read('xl/workbook.xml')).find('s:sheets', NS)
        sheet = next(s for s in sheets if s.attrib['name'] == 'Capacity _ploting')
        target = links[sheet.attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id']]
        # Verify header identity; never infer a cell by the shape of its data.
        with z.open('xl/'+target) as f:
            for _, el in ET.iterparse(f, events=['end']):
                if el.tag != '{'+NS['s']+'}row':
                    continue
                if int(el.attrib['r']) == 37:
                    labels = {''.join(x for x in c.attrib['r'] if x.isalpha()): strings[int(c.find('s:v',NS).text)].strip()
                              for c in el.findall('s:c',NS) if c.attrib.get('t') == 's'}
                    for name in names:
                        clock, capacity, label = COLUMNS[name]
                        if labels[clock] != 'Fast charges' or labels[capacity] != label:
                            raise ValueError('Unexpected worksheet identity')
                    break
        with z.open('xl/'+target) as f:
            for row, values in rows(f, columns):
                for name in names:
                    clock, capacity, _ = COLUMNS[name]
                    if clock in values and capacity in values:
                        result[name].append((values[clock], values[capacity], row))
    cases = []
    for name, values in result.items():
        a = np.asarray(values)
        if len(a) < 5 or not np.isfinite(a).all() or a[0,0] != 0 or np.any(np.diff(a[:,0]) <= 0) or np.any(a[:,1] <= 0):
            raise ValueError('Invalid capacity sequence: '+name)
        cases.append(dict(id=name, n=a[:,0], capacity=a[:,1], source_rows=a[:,2].astype(int).tolist()))
    return cases


def response(p, n, index):
    return np.exp(-np.exp(p[index])*(np.asarray(n)/1000)**p[-1])


def run(source, policy_path, output):
    policy = json.loads(policy_path.read_text())
    allowed(policy, policy['fit'])
    manifest = json.loads((source/'source-manifest.json').read_text())
    entry = next(f for f in manifest['files'] if f['path'].endswith('.xlsx'))
    path = source/entry['path']
    if entry['status'] != 'verified' or digest(path) != entry['sha256']:
        raise ValueError('Unverified workbook')
    output.mkdir(parents=True, exist_ok=False)
    cases = extract(path, policy, policy['fit'])
    size = len(cases)
    def residual(p):
        return np.concatenate([(response(p,c['n'],j)-c['capacity']/c['capacity'][0])/np.sqrt(len(c['n']))
                               for j,c in enumerate(cases)])
    result = least_squares(residual, np.r_[np.full(size,np.log(.3)),1.],
                           bounds=(np.r_[np.full(size,-10.),.2],np.r_[np.full(size,3.),6.]),max_nfev=2000)
    if not result.success:
        raise ValueError('Aging optimization failed')
    p = result.x
    # Predeclared transfer: 1-second negative-pulse cell uses standard negative
    # pulse coefficients unchanged. No use of its outcomes in the fit.
    development = extract(path, policy, policy['development_check'])
    reports, curves = {}, []
    for case in cases+development:
        name = case['id']
        is_fit = name in policy['fit']
        donor = name if is_fit else 'BOOST CHARGING WITH NEGATIVE PULSES'
        predicted = response(p,case['n'],policy['fit'].index(donor))*case['capacity'][0]
        err = (predicted-case['capacity'])/case['capacity'][0]
        reports[name] = dict(split='fit' if is_fit else 'development_other_protocol',
            parameter_donor=donor, rmse_fraction=float(np.sqrt(np.mean(err**2))),
            max_abs_fraction=float(np.max(abs(err))),checks=len(err),
            fast_charge_count_max=float(case['n'][-1]),source_rows=case['source_rows'])
        curves.append(dict(id=name,split=reports[name]['split'],cycle_count=case['n'].tolist(),
            measured_capacity_ah=case['capacity'].tolist(),predicted_capacity_ah=predicted.tolist(),
            rmse_fraction=reports[name]['rmse_fraction']))
    profile = dict(model_id=MODEL,qualification='candidate',native_installed=False,
        equation='C/C0 = exp[-a_protocol*(N_fast_charge/1000)^power]',power=float(p[-1]),
        coefficients={c['id']:dict(a_protocol=float(np.exp(p[j])),initial_measured_capacity_ah=float(c['capacity'][0])) for j,c in enumerate(cases)},
        temperature_c=25.,nominal_capacity_ah=3.,source=str(path),source_sha256=digest(path),
        split_policy=str(policy_path),split_policy_sha256=digest(policy_path),final_validation_opened=False,
        exposure='Published fast-charge/drive-cycle pairs; NOT EFC or Ah throughput',
        license='CC-BY-SA-4.0',attribution='Duque et al., Fifteen Minutes Fast Charge Aging Dataset, Borealis UYPYDJ v2',
        limits=['One cell per fitted protocol; cell variability and protocol effects are confounded',
                'Capacity summaries only; thermal history, charge energy and resistance not yet replayed',
                'Total protocol aging includes calendar effects; do not add a calendar law again',
                'Not microscopic R1 depletion, overcharge chemistry, or a universal current/temperature law'])
    save(output/'frozen-candidate.json',profile)
    save(output/'report.json',reports)
    save(output/'status.json',dict(kind='cycle_aging',model=MODEL,run=output.name,status='fixed-protocol first pass complete',
        stage='30T 25 C fast-charge aging',assessment='Four fit cells; unchanged negative-pulse law checked on 1-second variant',
        holdout='CC2 physical cell sealed',cases=curves))
    (output/'source.py').write_text(Path(__file__).read_text())
    print(json.dumps(reports,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source','policy','output'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    run(args.source,args.policy,args.output)
