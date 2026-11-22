"""Initial-only characterization with the frozen common dynamic circuit.

Other physical cells supply only their initial boundary characterization.
No later reference or second repeat influences these coordinates.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .ncr_thermal_inputs import BASE
from .ncr_frozen_campaign import POLICY
from .ncr_diffusion_data import load
from .thermal_charge_diffusion import Circuit
from .dynamic_charge_observation import characterize
from .sources import save,digest


def run(profile,output,cells):
    output.mkdir(parents=True,exist_ok=False)
    electrical=json.loads(profile.read_text());electrical['additive_age_transport']=False
    for key,field in (('reference_tau_25_s','tau_25_s'),('reference_r_25_ohm','r_25_ohm'),('reference_capacity_ah','capacity_ah')):
        electrical.setdefault(key,float(np.median([c[field] for c in electrical['cells'].values()])))
    roles={r['physical_cell']:r['role'] for r in json.loads(POLICY.read_text())['files']}
    save(output/'plan.json',dict(profile=str(profile),profile_sha256=digest(profile),cells=cells,
        final_opened=False,scope='Only initial first repeats identify initial boundaries; common law frozen'))
    circuit=Circuit(output/'kernel');refusals=[]
    for cell in cells:
        if roles[cell]=='final_validation':raise ValueError('Final cell sealed')
        if cell in electrical['cells']:continue
        original=BASE/cell/'metadata.json';metadata=json.loads(original.read_text());initial=[]
        for test in metadata['tests']:
            if not test['label'].startswith('RTP'):break
            if test.get('capacity_repeats'):initial.append(test)
        metadata['references']=[dict(test=t['test'],absolute_day=t['start_day']) for t in initial]
        index=output/(cell+'-initial-index.json');save(index,metadata)
        boundary=[]
        rows=load(cell,metadata_path=index,repeats=(0,),boundary_refusals=boundary,temperature_history=True)
        try:
            seed=[electrical['reference_capacity_ah'],np.log(electrical['reference_tau_25_s']),np.log(electrical['reference_r_25_ohm'])]
            # Match the frozen five-temperature fresh fit's objective. The
            # aged cutoff-priority objective must not redefine fresh offsets.
            target=characterize(circuit,rows,electrical,capacity_upper=3.6,seed=seed,cutoff_weight=0.)
            q,tau,r=target['parameters']
            electrical['cells'][cell]=dict(capacity_ah=q,tau_25_s=float(np.exp(tau)),r_25_ohm=float(np.exp(r)))
            save(output/(cell+'.json'),dict(target=target,initial_tests=[r['test'] for r in rows],boundary_refusals=boundary,
                                          source_metadata_sha256=digest(original)))
            print(cell,electrical['cells'][cell],len(rows),'initial tests',flush=True)
        except ValueError as error:
            refusals.append(dict(cell=cell,reason=str(error)));print(cell,'REFUSED',str(error),flush=True)
        save(output/'frozen-electrical.json',electrical);save(output/'refusals.json',refusals)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--cells',nargs='+',required=True)
    a=parser.parse_args();run(a.profile,a.output,a.cells)
