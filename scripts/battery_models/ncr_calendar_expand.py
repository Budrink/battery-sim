"""Add verified L205 training condition to the retained NCR calendar family."""
import argparse
import json
from pathlib import Path

import numpy as np

from .ncr18650b_aging_refine import fit, response
from .sources import save, digest


def run(output):
    prior_path=Path('examples/battery-models/panasonic-ncr18650b-calendar-v1.json')
    prior=json.loads(prior_path.read_text())['parameters']
    manifests=sorted(Path('data/calibration').glob('model-ncr18650b-source-20261119-*/manifest.json'))
    new=Path('data/calibration/model-ncr18650b-expansion-20261119-r1/L205')
    manifests += [new/'fit-source/manifest.json', new/'development-source/manifest.json']
    cases={};inputs=[]
    for path in manifests:
        for row in json.loads(path.read_text())['cases']:
            if row['split'] not in ('fit','development_check') or row['id'] in cases:
                continue
            data=path.parent/(row['id']+'.json')
            if 'derived_sha256' in row and digest(data)!=row['derived_sha256']:raise ValueError('Prepared data changed')
            c=json.loads(data.read_text())
            if c['condition']['kind']!='calendar_with_characterization':continue
            cases[c['id']]=c;inputs.append(dict(path=str(data),sha256=digest(data)))
    train=[c for c in cases.values() if c['split']=='fit']
    if {c['id'] for c in train}!=set(prior['training_cells'])|{'2_114'}:
        raise ValueError('Unexpected training partition')
    output.mkdir(parents=True,exist_ok=False)
    (output/'source.py').write_bytes(Path(__file__).read_bytes())
    (output/'family.py').write_bytes(Path(__file__).with_name('ncr18650b_aging_refine.py').read_bytes())
    save(output/'plan.json',dict(prior=str(prior_path),prior_sha256=digest(prior_path),inputs=inputs,
        training_cells=[c['id'] for c in train],scope='Seven nominal storage protocols including checkups; total aging only',
        final_cells_read=False,native_installed=False))
    parameters,search=fit(train,np.asarray(prior['parameters']),lambda k:np.ones(len(k),dtype=bool))
    model=dict(prior,parameters=parameters.tolist(),training_cells=[c['id'] for c in train],
        development_cells=[c['id'] for c in cases.values() if c['split']=='development_check'],
        retained_prior=str(prior_path),retained_prior_sha256=digest(prior_path),source_series=str(output),
        epsilon=float(np.exp(parameters[7])),apparent_activation_energies_j_mol=[float(parameters[k]*1000*8.314462618) for k in (1,4)])
    save(output/'frozen-candidate.json',model)
    reports={};curves=[]
    for c in cases.values():
        y=np.asarray([r['capacity_ah'] for r in c['references']]);v=y[0]*response(parameters,c)
        old=y[0]*response(np.asarray(prior['parameters']),c);e=(v-y)/y[0]
        reports[c['id']]=dict(split=c['split'],protocol=c['protocol'],rmse_fraction=float(np.sqrt(np.mean(e*e))),
            max_abs_fraction=float(abs(e).max()),baseline_rmse_fraction=float(np.sqrt(np.mean(((old-y)/y[0])**2))))
        curves.append(dict(id=c['id']+' / '+c['protocol'],split=c['split'],days=[r['days'] for r in c['references']],
            measured_capacity_ah=y.tolist(),predicted_capacity_ah=v.tolist(),rmse_fraction=reports[c['id']]['rmse_fraction']))
    save(output/'report.json',dict(cases=reports,search=search))
    save(output/'status.json',dict(kind='calendar_capacity',model='panasonic-ncr18650b',run=output.name,cases=curves,
        status='expanded calendar candidate complete',stage='Seven storage conditions; retained shared law',
        holdout='Final cells excluded',assessment='Other-cell development checks; calendar and characterization remain inseparable'))
    print(json.dumps(reports,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path)
    run(p.parse_args().output)
