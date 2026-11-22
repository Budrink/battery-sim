"""Frozen fresh-temperature circuit replay, including withheld second repeats."""
import argparse
import json
from pathlib import Path

import numpy as np

from .charge_diffusion import initial_occupancy
from .ncr_diffusion_data import load
from .ncr_diffusion_fit import gui_case
from .thermal_charge_diffusion import Circuit, voltage, conditional_cutoff
from .sources import save,digest


def assess(run,output,monitor=False):
    output.mkdir(parents=True,exist_ok=False)
    frozen_path=run/'frozen-candidate.json';frozen=json.loads(frozen_path.read_text())
    plan=json.loads((run/'plan.json').read_text());audit=Path(plan['audit'])
    common=frozen['common'];circuit=Circuit(output/'kernel')
    save(output/'plan.json',dict(run=str(run),frozen_sha256=digest(frozen_path),final_opened=False,
        scope='Same initial five-temperature block; second repeats excluded from coefficient fit'))
    status=dict(kind='electrical',model='panasonic-ncr18650b',run=output.name,status='running',
        stage='Frozen fresh-temperature circuit: first and withheld second repeats',
        holdout='Second repeats withheld; these four physical cells used for fitting; final sealed',cases=[])
    save(output/'status.json',status)
    if monitor:
        live=Path('data/calibration/model-electrical-live/status.json');temp=live.with_suffix('.new')
        temp.unlink(missing_ok=True);temp.symlink_to((output/'status.json').resolve());temp.replace(live)
    reports=[]
    for cell in plan['cells']:
        rows=load(cell,metadata_path=audit/(cell+'-initial-index.json'),repeats=(0,1),temperature_history=True)
        material=frozen['cells'][cell]
        for row in rows:
            parameters=dict(capacity=material['capacity_ah'],fraction=common['surface_fraction'],
                tau_25=material['tau_25_s'],theta_tau=frozen['theta_tau'],fast_r=common['fast_r_ohm'],
                initial_soc=initial_occupancy(row['initial_v'],common['ocv_parameters']))
            if frozen.get('slow_ratio') is not None:
                parameters.update(slow_ratio=frozen['slow_ratio'],deep_fraction=frozen['deep_fraction'])
            method=circuit.three_volume if 'slow_ratio' in parameters else circuit.trajectory
            state=method(row['full_time'],row['full_current'],row['full_temperature'],**parameters)
            selected={k:v[row['selected']] for k,v in state.items() if k!='fractions'}
            volts=voltage(selected,row['full_current'][row['selected']],row['full_temperature'][row['selected']],
                          common['ocv_parameters'],material['r_25_ohm'],frozen['theta_r'],optimizer_extension=True)
            event=conditional_cutoff(circuit,row['full_time'],row['full_current'],row['full_temperature'],
                row['duration_s'],parameters,common['ocv_parameters'],material['r_25_ohm'],frozen['theta_r'])
            errors=volts-row['voltage']
            report=dict(cell=cell,test=row['test'],repeat=row['repeat'],capacity_ah=row['capacity_ah'],
                predicted_capacity_ah=event['capacity_ah'],error_ah=event['capacity_ah']-row['capacity_ah'],event=event,
                loaded_rmse_v=float(np.sqrt(np.mean(errors[row['loaded']]**2))),
                rest_rmse_v=float(np.sqrt(np.mean(errors[row['rest']]**2))))
            reports.append(report);status['cases'].append(gui_case(row,volts))
        save(output/'report.json',reports);save(output/'status.json',status)
        print(cell,flush=True)
    summary={}
    for repeat in (0,1):
        error=np.array([r['error_ah'] for r in reports if r['repeat']==repeat])
        summary[str(repeat)]=dict(points=len(error),rmse_ah=float(np.sqrt(np.mean(error**2))),
                                  max_abs_ah=float(max(abs(error))),within_0_1ah=int((abs(error)<=.1).sum()))
    save(output/'summary.json',summary);print(summary,flush=True)
    status.update(status='complete; conditional electrical candidate',stage='Frozen fresh-temperature circuit; capacity audit saved')
    save(output/'status.json',status)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--monitor',action='store_true')
    args=parser.parse_args();assess(args.run,args.output,args.monitor)
