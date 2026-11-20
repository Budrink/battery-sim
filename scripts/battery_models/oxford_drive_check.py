"""Unfitted fresh Kokam example charge/drive check, including the full prefix."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from .multi_rc import evaluate
from .sources import digest, save


def run(profile_path, output):
    model = json.loads(profile_path.read_text())
    if model['model_id'] != 'kokam-slpb533459h4':
        raise ValueError('Wrong cell model')
    source = Path('data/experiments/kokam-oxford-v1/raw/ExampleDC_C1.mat')
    output.mkdir(parents=True, exist_ok=False)
    save(output/'plan.json',dict(profile=str(profile_path),profile_sha256=digest(profile_path),
        source=str(source),source_sha256=digest(source),refit=False,qualification='development only',
        initial_condition='Initial current zero; initial SOC inferred once from first observed voltage and frozen OCV; initial RC zero. No later SOC/voltage feedback.',
        input='Complete charge and subsequent drive, original seconds/mA/mAh; no reset at charge/drive boundary',
        limitations='Initial rest/polarization and original cell identity are incompletely documented; no independent qualification'))
    (output/'source.py').write_bytes(Path(__file__).read_bytes())
    raw = loadmat(source,simplify_cells=True)['ExampleDC_C1']
    t = np.r_[raw['ch']['t'],raw['dc']['t']].astype(float)
    i = np.r_[raw['ch']['i'],raw['dc']['i']].astype(float)/1000
    measured = np.r_[raw['ch']['v'],raw['dc']['v']].astype(float)
    temp = np.r_[raw['ch']['T'],raw['dc']['T']].astype(float)
    if abs(i[0])>1e-6 or np.any(np.diff(t)<0):raise ValueError('Unknown initial-current or clock boundary')
    if not model['ocv_v'][0]<=measured[0]<=model['ocv_v'][-1]:raise ValueError('Initial voltage outside frozen OCV')
    initial_soc=float(np.interp(measured[0],model['ocv_v'],model['soc']))
    capacity=model['c20_discharge_capacity_ah']
    q=np.r_[0.,np.cumsum(np.diff(t)*i[1:])/3600]
    counter=np.r_[raw['ch']['q']-raw['ch']['q'][0],
                  raw['ch']['q'][-1]-raw['ch']['q'][0]+raw['dc']['q']-raw['dc']['q'][0]]/1000
    trace=dict(time=t,current=i,voltage=measured,temperature_c=temp,ah=(initial_soc-1)*capacity+q,
               source_sha256=digest(source),current_interpolation='right_hold')
    metrics, prediction=evaluate(model,trace)
    metrics.update(initial_soc=initial_soc,counter_vs_integrated_max_error_ah=float(max(abs(q-counter))),
                   refit=False,qualification='development; initial voltage conditions initial SOC',
                   parameters_unchanged=digest(profile_path)==json.loads((output/'plan.json').read_text())['profile_sha256'])
    np.savez_compressed(output/'trajectory.npz',time_s=t,current_a=i,measured_voltage_v=measured,
                        predicted_voltage_v=prediction,soc=1+trace['ah']/capacity,measured_temperature_c=temp)
    save(output/'report.json',metrics)
    save(output/'status.json',dict(kind='electrical',model=model['model_id'],run=output.name,status='frozen example check complete',
        stage='Whole charge and urban drive; original physical time',holdout='No Cell4/8 electrical observations read',
        assessment='No refit; initial voltage used once for initial SOC, initial RC assumed zero',
        cases=[dict(id='ExampleDC_C1 complete charge and drive',split='development',time_s=t.tolist(),
            measured_voltage_v=measured.tolist(),predicted_voltage_v=prediction.tolist(),voltage_rmse_v=metrics['voltage_rmse_v'])]))
    print(json.dumps(metrics,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();run(args.profile,args.output)
