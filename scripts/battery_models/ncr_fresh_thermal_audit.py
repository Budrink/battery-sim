"""Identify the initial five-temperature electrical tests before any aging fit.

Only the initial RTP block and first repeats are opened for characterization.
An explicit capacity bound is an uncertainty bound, not nominal capacity.
"""
import argparse
import json
from pathlib import Path

from .ncr_thermal_inputs import BASE
from .ncr_diffusion_data import load
from .ncr_initial_characterization import characterize
from .ncr_aging_split import training_allowed
from .ncr_frozen_campaign import POLICY
from .sources import save, digest


def audit(cells, output, capacity_upper, legacy_fit_plan=None):
    output.mkdir(parents=True,exist_ok=False)
    common_path=Path('data/calibration/model-ncr-charge-diffusion-20261120-r5/frozen-common.json')
    common=json.loads(common_path.read_text())
    roles={r['physical_cell']:r['role'] for r in json.loads(POLICY.read_text())['files']}
    save(output/'plan.json',dict(cells=cells,capacity_upper_ah=capacity_upper,
        common=str(common_path),common_sha256=digest(common_path),
        legacy_fit_plan=str(legacy_fit_plan) if legacy_fit_plan else None,
        final_opened=False,first_repeat_only=True,scope='Initial RTP block only; conditional circuit audit'))
    reports=[]
    for cell in cells:
        if not training_allowed(cell,roles[cell],legacy_fit_plan):
            raise ValueError('Fresh characterization audit restricted to declared training cells')
        original=BASE/cell/'metadata.json'
        metadata=json.loads(original.read_text())
        initial=[]
        for test in metadata['tests']:
            if not test['label'].startswith('RTP'):break
            initial.append(test)
        # This derived index selects existing raw tests. It neither changes
        # samples nor repairs source timestamps/counters.
        metadata['references']=[dict(test=t['test'],absolute_day=t['start_day']) for t in initial if t.get('capacity_repeats')]
        derived=output/(cell+'-initial-index.json');save(derived,metadata)
        refusals=[];rows=load(cell,metadata_path=derived,repeats=(0,),boundary_refusals=refusals)
        by_test={t['test']:t for t in initial}
        for row in rows:
            test=by_test[row['test']];repeat=test['capacity_repeats'][0]
            item=dict(cell=cell,test=row['test'],label=test['label'],
                      temperature_c=repeat['temperature_median_c'],
                      measured_capacity_ah=row['capacity_ah'],
                      source_metadata_sha256=digest(original))
            try:item['characterization']=characterize(row,common,capacity_upper_ah=capacity_upper)
            except ValueError as error:item['refusal']=str(error)
            reports.append(item)
        save(output/(cell+'-boundary-refusals.json'),refusals)
        save(output/'report.json',reports)
        print(cell,[(r['label'],round(r['measured_capacity_ah'],3),
                    round(r['characterization']['nuisance_Q_ah'],3) if 'characterization' in r else r['refusal'])
                   for r in reports if r['cell']==cell],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--cells',nargs='+',required=True)
    parser.add_argument('--capacity-upper',type=float,required=True)
    parser.add_argument('--legacy-fit-plan',type=Path)
    args=parser.parse_args()
    audit(args.cells,args.output,args.capacity_upper,args.legacy_fit_plan)
