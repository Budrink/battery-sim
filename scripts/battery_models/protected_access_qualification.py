"""Independent integration and input-grid checks for a frozen protected fit."""
import argparse
import json
from pathlib import Path

import numpy as np

from .protected_access import simulate as reference
from .protected_access_fast import Simulator
from .sources import digest,save
from .state_aging_pair import CELLS,load_case
from .repeat_access_data import load as load_pairs,first_prediction


def run(fit_run,output,fine_inputs):
    output.mkdir(parents=True,exist_ok=False)
    frozen=fit_run/'frozen-candidate.json'
    fit=json.loads(frozen.read_text());p=fit['parameters']
    dependent=fit['plan'].get('damage_dependent_blocking',True)
    simulator=Simulator(output/'kernel',damage_dependent=dependent)
    cases=[]
    for _,cell,_ in CELLS:
        cache=Path(fit['plan']['input_cache'])
        paired=(cache/(cell+'-repeats.json')).is_file()
        loader=load_pairs if paired else load_case
        coarse=loader(cache,cell)
        fine=loader(fine_inputs,cell)
        if coarse['raw_sha256']!=fine['raw_sha256']:raise ValueError('Different input sources')
        np.testing.assert_array_equal(coarse['days'],fine['days'])
        np.testing.assert_array_equal(coarse['capacity'],fine['capacity'])
        actual=simulator(p,coarse)
        expected=reference(p,coarse,damage_dependent=dependent)
        dense=simulator(p,fine,subdivisions=4)
        row=dict(id=cell,independent_integrator_max_ah=float(np.max(abs(actual['prediction']-expected['prediction']))*coarse['capacity'][0]),
            independent_state_max=float(max(np.max(abs(actual[k]-expected[k])) for k in ('damage','blocked_stock','available'))),
            input_refinement_max_pp=float(np.max(abs(actual['prediction']-dense['prediction']))*100),
            fine_input_sha256=digest(fine_inputs/(cell+'-input.npz')),
            coarse_bin_days=coarse['bin_days'],fine_bin_days=fine['bin_days'],
            coarse_voltage_bin=coarse['voltage_bin_v'],fine_voltage_bin=fine['voltage_bin_v'])
        if paired:
            row['first_endpoint_refinement_max_pp']=float(np.max(abs(first_prediction(coarse,actual)-first_prediction(fine,dense)))*100)
            row['pair_contrast_refinement_max_ah']=float(np.max(abs(
                (actual['prediction']-first_prediction(coarse,actual))-(dense['prediction']-first_prediction(fine,dense))))*coarse['capacity'][0])
        cases.append(row);print(json.dumps(row),flush=True)
    save(output/'report.json',dict(frozen_sha256=digest(frozen),fit_run=str(fit_run),cases=cases,
        solver_crosscheck_passed=all(c['independent_integrator_max_ah']<1e-6 for c in cases),
        cuda_qualified=False,native_installed=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fit_run',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--fine-inputs',type=Path,default=Path('data/development/ncr-reversible-quadrature-20261120-r2'))
    args=parser.parse_args();run(args.fit_run,args.output,args.fine_inputs)
