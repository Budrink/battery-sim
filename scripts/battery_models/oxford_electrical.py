"""Fresh Kokam discharge electrical candidate from two known CC currents.

Four whole training cells; Cell6/7 development, Cell4/8 never decoded here.
The source does not log current in characterization. Reconstruct interval-mean
current from signed charge differences and the actual MATLAB-day clock; this
is conditional input evidence, not an independently measured current check.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from .characterization import SOC
from .electrical_campaign import row
from .multi_rc import solve, evaluate
from .oxford import calibration_cells
from .sources import digest, save


def read_cell(path, name):
    fresh = loadmat(path, variable_names=[name], simplify_cells=True)[name]['cyc0000']
    rows = []
    for key, current in (('OCVdc', -.04), ('C1dc', -.740)):
        raw = fresh[key]
        clock = np.asarray(raw['t'], dtype=float)
        t = (clock-clock[0])*86400.
        q = (np.asarray(raw['q'], dtype=float)-raw['q'][0])/1000
        if np.any(np.diff(t)<=0) or not all(np.isfinite(raw[k]).all() for k in ('t','q','v','T')):
            raise ValueError('Invalid source clock/data: '+name+'/'+key)
        interval_current=np.diff(q)*3600/np.diff(t)
        # Training-source audit: the four nominal 40mA channels actually give
        # 37.626..39.042mA from charge/time. Keep these inputs; do not rescale the
        # clock or charge to nominal. The broad gate only identifies the CC family.
        if abs(np.median(interval_current)/current-1)>.10 or np.any(interval_current>=0):
            raise ValueError('Charge-derived input inconsistent with nominal CC: '+name+'/'+key)
        inferred=np.r_[interval_current[0],interval_current]
        error=q-np.r_[0.,np.cumsum(np.diff(t)*inferred[1:])/3600]
        trace = dict(time=t,current=inferred,ah=q,voltage=np.asarray(raw['v']),
                     temperature_c=np.asarray(raw['T']),current_interpolation='right_hold',
                     source=str(path),source_sha256=digest(path),counter_error_ah=float(max(abs(error))),
                     inferred_current_range_a=[float(min(interval_current)),float(max(interval_current))],
                     nominal_current_a=current,nominal_counter_discrepancy_ah=float(max(abs(q-current*t/3600))))
        rows.append(row(name+'/'+key,trace,family=key))
    return rows


def run(output):
    source=Path('data/experiments/kokam-oxford-v1/raw/Oxford_Battery_Degradation_Dataset_1.mat')
    policy_path=Path('data/model-registry/splits/kokam-oxford-v1-v1.json')
    fit_names,dev_names=calibration_cells(json.loads(policy_path.read_text()))
    prior_path=Path('data/calibration/model-aging-kokam-20261119-r1/frozen-candidate.json')
    wrapper=json.loads(prior_path.read_text());prior=wrapper.get('parameters',wrapper)
    output.mkdir(parents=True,exist_ok=False)
    for name in ('oxford_electrical.py','oxford.py','multi_rc.py','polarization.py','characterization.py','electrical_campaign.py'):
        (output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    save(output/'plan.json',dict(source=str(source),source_sha256=digest(source),policy=str(policy_path),
        policy_sha256=digest(policy_path),retained_aging_ocv_seed=str(prior_path),seed_sha256=digest(prior_path),
        training_cells=fit_names,development_cells=dev_names,final_cells_decoded=False,
        scope='Fresh 40C OCVdc/C1dc only; full discharge records, initial RC zero disclosed; source-Ah conditional',
        time='Original MATLAB day clock converted to seconds relative to first recorded sample; verified against known CC charge',
        current='Right-held interval mean reconstructed from source signed charge/time; nominal -0.04/-0.740 A differs slightly; no independent current evidence',
        selection='300s training-cell blocks only; same shared model for all cells',
        limits='No charge, aged impedance, dynamic-drive, thermal or native qualification'))
    status=dict(kind='electrical',model='kokam-slpb533459h4',run=output.name,status='running',cases=[],
                stage='Fresh two-current discharge characterization',holdout='Cell4/8 excluded from electrical decoding',
                assessment='Four fit cells, two other-cell development checks; interval current inferred from source charge/time')
    save(output/'status.json',status)
    link=Path('data/calibration/model-electrical-live/status.json');temp=link.with_name('status.kokam.tmp')
    temp.unlink(missing_ok=True);temp.symlink_to((output/'status.json').resolve());temp.replace(link)
    rows=[r for name in fit_names for r in read_cell(source,name)]
    for r in rows:r['weight']=1/len(rows)
    capacity=float(np.mean([-r['trace']['ah'][-1] for r in rows if r['family']=='OCVdc']))
    seed=dict(c20_discharge_capacity_ah=capacity,soc=SOC.tolist(),
              ocv_v=np.interp(SOC,prior['ocv_soc'],prior['fresh_pseudo_ocv_v']).tolist(),
              r0_ohm=[.01]*len(SOC),r1_ohm=.02,tau_s=30.,polarization_capacitance_f=1500.)
    save(output/'seed.json',seed)
    model=solve(rows,seed)
    model.update(model_id='kokam-slpb533459h4',qualification='candidate',native_installed=False,
        geometry='pouch',temperature_c=40.,training_cells=fit_names,development_cells=dev_names,
        source=str(source),source_sha256=digest(source),split_policy=str(policy_path),
        source_aging_seed=str(prior_path),source_aging_seed_sha256=digest(prior_path),
        observed_scope='Fresh OCVdc/C1dc only; charge-derived interval input and source-Ah conditional',
        license='ODbL-1.0; individual contents DbCL-1.0',attribution=prior['attribution'],
        limits=['No cylindrical or FSRI thermal coefficients transferred to this pouch cell',
                'Effective electrical relaxation; parameters not uniquely identified from two CC levels',
                'No charge, aged electrical, transient-drive or autonomous thermal qualification'])
    save(output/'frozen-candidate.json',model)
    report=[]
    for split,collection in (('fit',rows),('development_check',[r for name in dev_names for r in read_cell(source,name)])):
        for r in collection:
            a=r['trace'];metrics,v=evaluate(model,a)
            metrics.update(id=r['id'],split=split,counter_error_ah=a['counter_error_ah'],
                           inferred_current_range_a=a['inferred_current_range_a'],nominal_current_a=a['nominal_current_a'],
                           nominal_counter_discrepancy_ah=a['nominal_counter_discrepancy_ah'],
                           observed_temperature_c=[float(a['temperature_c'].min()),float(a['temperature_c'].max())])
            report.append(metrics)
            ids=np.unique(np.linspace(0,len(v)-1,min(len(v),1600)).astype(int))
            status['cases'].append(dict(id=r['id'],split=split,time_s=a['time'][ids].tolist(),
                measured_voltage_v=a['voltage'][ids].tolist(),predicted_voltage_v=v[ids].tolist(),voltage_rmse_v=metrics['voltage_rmse_v']))
    save(output/'report.json',report)
    status.update(status='fresh discharge candidate evaluated',stage='Fit frozen before two other-cell checks')
    save(output/'status.json',status)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    run(parser.parse_args().output)
