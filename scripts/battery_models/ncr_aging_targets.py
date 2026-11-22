"""Conditional first-repeat electrical coordinates, never lifetime parameters.

Q/tau/R are jointly inferred from each measured CC/rest trace with the common
circuit frozen. They are uncertain intermediate observations, not independent
measurements, and no per-cell age-dependent coefficient is promoted.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .ncr_diffusion_data import load
from .ncr_initial_characterization import characterize
from .ncr_frozen_campaign import POLICY
from .ncr_thermal_inputs import BASE
from .sources import save,digest
from .ncr_aging_split import training_allowed


def prepare(cell,output,common,legacy_fit_plan=None):
    role=next(r['role'] for r in json.loads(POLICY.read_text())['files'] if r['physical_cell']==cell)
    if not training_allowed(cell,role,legacy_fit_plan):raise ValueError('Cell excluded from training')
    refused=[]
    rows=load(cell,metadata_path=BASE/cell/'metadata.json',repeats=(0,),boundary_refusals=refused)
    reports=[]
    for row in rows:
        try:
            value=characterize(row,common)
            reports.append(dict(test=row['test'],day=row['day'],parameters=[value['nuisance_Q_ah'],float(np.log(value['tau_s'])),float(np.log(value['r_ohm']))],check=value['check']))
        except ValueError as error:refused.append(dict(test=row['test'],reason=str(error)))
    save(output/(cell+'.json'),dict(cell=cell,role=role,legacy_fit_plan=str(legacy_fit_plan) if legacy_fit_plan else None,legacy_fit_sha256=digest(legacy_fit_plan) if legacy_fit_plan else None,rows=reports,refused=refused,source_sha256=rows[0]['source_sha256'],
         scope='Each first repeat independently characterizes uncertain Q/tau/R using frozen common circuit. No second repeat fit; no age coefficients per cell.'))
    print(cell,'targets',len(reports),'refused',len(refused),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--cells',nargs='+',required=True);p.add_argument('--resume',action='store_true');p.add_argument('--legacy-fit-plan',type=Path);a=p.parse_args()
    common=json.loads(Path('data/calibration/model-ncr-charge-diffusion-20261120-r5/frozen-common.json').read_text())
    a.output.mkdir(parents=True,exist_ok=a.resume)
    if not (a.output/'plan.json').exists():save(a.output/'plan.json',dict(common=common,cells=a.cells,final_opened=False,first_repeat_only=True))
    for c in a.cells:
        if (a.output/(c+'.json')).exists():continue
        prepare(c,a.output,common,a.legacy_fit_plan)
    plan=json.loads((a.output/'plan.json').read_text())
    plan['prepared_cells']=sorted(p.stem for p in a.output.glob('2_*.json'))
    save(a.output/'plan.json',plan)
