"""Replay a saved NCR model without fitting; optional existing GUI monitor."""
import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np

from .diffusion_aging_model import FrozenDiffusionAging,read_profile
from .ncr_diffusion_data import load as electrical_data
from .repeat_access_data import load
from .sources import save,digest


def run(profile_path,characterization,output,inputs=None,cells=('2_117','2_079','2_118','2_081'),monitor=False):
    frozen,profile=read_profile(profile_path)
    inputs=inputs or Path(profile['evidence']['input_source'])
    initial=json.loads(characterization.read_text())
    output.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(profile_path,output/'profile.json')
    for name in ('ncr_diffusion_replay.py','diffusion_aging_model.py','diffusion_aging_observation.py','maturation.py','maturation_kernel.cpp','charge_diffusion.py'):
        shutil.copyfile(Path(__file__).with_name(name),output/name)
    save(output/'plan.json',dict(profile=str(profile_path),profile_sha256=digest(profile_path),
        characterization=str(characterization),characterization_sha256=digest(characterization),
        characterization_scope='Only initial first-repeat tau/R used; no later characterization targets or capacities in state/prediction',
        inputs=str(inputs),input_manifest_sha256=digest(inputs/'manifest.json'),
        same_qualified_inputs=digest(inputs/'manifest.json')==profile['evidence']['input_manifest_sha256'],
        scope='Frozen conditional replay, no fitting; observed initial voltage and temperature per discharge',
        native=False,final_cells_opened=False))
    state=dict(kind='calendar_capacity',model='panasonic-ncr18650b',run=output.name,
        status='running',stage='Frozen model replay; no optimizer',cases=[],holdout='Second repeats and118 checks; final cells sealed')
    save(output/'status.json',state)
    if monitor:
        live=Path('data/calibration/model-electrical-live/status.json');tmp=live.with_suffix('.new')
        tmp.unlink(missing_ok=True);tmp.symlink_to((output/'status.json').resolve());tmp.replace(live)
    model=FrozenDiffusionAging(frozen,output/'kernel');started=time.monotonic();reports=[]
    for cell in cells:
        if cell not in ('2_117','2_079','2_118','2_081'):raise ValueError('Cell not opened for this development replay')
        case=load(inputs,cell)
        if digest(Path(case['raw']))!=case['raw_sha256']:raise ValueError('Raw source identity changed')
        tau,resistance=np.exp(initial[cell][0]['parameters'][1:3]);temperature0=case['repeat_rows'][0]['first_temperature_c']
        trajectory=model.history(case,initial_tau_s=tau,initial_temperature_c=temperature0)
        electrical=electrical_data(cell)
        for repeat in (0,1):
            rows=[r for r in electrical if r['repeat']==repeat]
            positions=case['first_positions'] if repeat==0 else case['positions']
            key='first_temperature_c' if repeat==0 else 'second_temperature_c'
            result=model.discharge(trajectory['persistent'][positions],trajectory['labile'][positions],
                initial_tau_s=tau,initial_r_ohm=resistance,initial_temperature_c=temperature0,
                temperature_c=[r[key] for r in case['repeat_rows']],current_a=[r['current_a'] for r in rows],initial_voltage_v=[r['initial_v'] for r in rows])
            measured=np.array([r['capacity_ah'] for r in rows]);predicted=result['capacity_ah'];error=predicted-measured
            change=np.diff(measured);significant=abs(change)>=.03
            report=dict(cell=cell,repeat=repeat,rmse_ah=float(np.sqrt(np.mean(error**2))),max_abs_ah=float(max(abs(error))),
                over_tolerance=int(np.count_nonzero(abs(error)>.1)),all_voltage_cutoffs=bool(np.all(result['event']=='voltage_cutoff')),
                significant_changes=int(np.count_nonzero(significant)),
                missed_change_directions=int(np.count_nonzero(significant & (change*np.diff(predicted)<=0))),
                measured_capacity_ah=measured.tolist(),predicted_capacity_ah=predicted.tolist(),
                error_ah=error.tolist(),days=case['edges'][positions].tolist(),
                parameters=result['parameters'].tolist(),seconds=result['seconds'].tolist(),
                persistent=trajectory['persistent'][positions].tolist(),labile=trajectory['labile'][positions].tolist())
            reports.append(report)
            state['cases'].append(dict(id=f'{cell}/repeat{repeat+1}',split='training' if repeat==0 and cell!='2_118' else 'development check',
                days=case['edges'][positions].tolist(),measured_capacity_ah=measured.tolist(),predicted_capacity_ah=predicted.tolist(),rmse_fraction=report['rmse_ah']/measured[0]))
        state['wall_s']=time.monotonic()-started;save(output/'status.json',state)
        print(cell,'replayed',flush=True)
        del case,trajectory
    save(output/'report.json',reports)
    save(output/'acceptance.json',dict(working_tolerance_ah=.1,
        all_points_within_tolerance=all(r['over_tolerance']==0 and r['all_voltage_cutoffs'] for r in reports),
        experimental_validation=False,scope='Frozen conditional development replay; no independent final validation'))
    second=[r for r in reports if r['repeat']==1]
    total=sum(len(r['error_ah']) for r in second)
    failed=sum(r['over_tolerance'] for r in second)
    maximum=max(r['max_abs_ah'] for r in second)
    state.update(status='complete; frozen replay',
        stage=f'Saved conditional model; second repeats {total-failed}/{total} within 0.1 Ah; max {maximum:.3f} Ah',
        wall_s=time.monotonic()-started)
    save(output/'status.json',state)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--characterization',type=Path,required=True)
    parser.add_argument('--inputs',type=Path);parser.add_argument('--monitor',action='store_true')
    parser.add_argument('--cells',nargs='+',choices=('2_117','2_079','2_118','2_081'),default=('2_117','2_079','2_118','2_081'))
    args=parser.parse_args();run(args.profile,args.characterization,args.output,args.inputs,args.cells,args.monitor)
