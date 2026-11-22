"""Numerical checks for the offline maturation law, independent of data fit."""
import argparse
import json
from pathlib import Path

import numpy as np

from .maturation import Simulator,reference
from .repeat_access_data import load,first_prediction
from .sources import save,digest
from .state_aging_pair import CELLS


def run(fitted,output,fine_inputs):
    output.mkdir(parents=True,exist_ok=False)
    frozen=json.loads((fitted/'frozen-candidate.json').read_text());p=frozen['parameters']
    inputs=Path(frozen['plan']['input_cache']);power=frozen['plan'].get('recovery_power',0.);relative=frozen['plan'].get('load_per_surviving',False);sim=Simulator(output/'kernel',power,relative);reports=[]
    for _,cell,_ in CELLS:
        c=load(inputs,cell);actual=sim(p,c);expected=reference(p,c,recovery_power=power,load_per_surviving=relative)
        scale=c['capacity'][0];fp=first_prediction(c,actual)
        row=dict(id=cell,independent_max_capacity_ah=float(np.max(abs(actual['prediction']-expected['prediction']))*scale),
                 independent_max_state=float(max(np.max(abs(actual[k]-expected[k])) for k in ('persistent','labile','available'))),
                 persistent_monotone=bool(np.all(np.diff(actual['persistent'])>=0)),
                 minimum_labile=float(actual['labile'].min()),minimum_available=float(actual['available'].min()),
                 mass_residual=float(np.max(abs(actual['persistent']+actual['labile']+actual['available']-1))))
        fine=load(fine_inputs,cell);refined=sim(p,fine)
        row.update(second_endpoint_refinement_pp=float(np.max(abs(actual['prediction']-refined['prediction']))*100),
                   first_endpoint_refinement_pp=float(np.max(abs(fp-first_prediction(fine,refined)))*100),
                   repeat_contrast_refinement_ah=float(np.max(abs((actual['prediction']-fp)-(refined['prediction']-first_prediction(fine,refined))))*scale))
        reports.append(row);print(json.dumps(row),flush=True)
    result=dict(cases=reports,frozen_sha256=digest(fitted/'frozen-candidate.json'),
        fine_input_manifest_sha256=digest(fine_inputs/'manifest.json'),native_checked=False,cuda_checked=False,
        qualified_offline=all(r['independent_max_capacity_ah']<1e-6 and r['second_endpoint_refinement_pp']<.05 and r['first_endpoint_refinement_pp']<.05 and r['persistent_monotone'] and r['minimum_labile']>=0 and r['minimum_available']>=0 and r['mass_residual']<1e-12 for r in reports))
    save(output/'report.json',result)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('fitted',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--fine-inputs',type=Path,default=Path('data/development/ncr-repeat-access-inputs-20261120-r2'))
    args=parser.parse_args();run(args.fitted,args.output,args.fine_inputs)
