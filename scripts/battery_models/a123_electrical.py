"""Fresh cylindrical A123 electrical characterization, separate from aging.

Only 95k fresh HPPC/1Ca select parameters. 1Cb and the 300k fresh cell are
development checks; the complete 206k physical cell remains sealed. No FSRI
thermal coefficients or pouch geometry are used. No autonomous thermal claim.
"""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.optimize import isotonic_regression

from .characterization import SOC, load
from .electrical_campaign import row
from .multi_rc import solve, evaluate
from .sources import digest, save

ROOT = Path('data/experiments/a123-26650-aging-v1')
MODEL = 'a123-anr26650m1-b'


def extract(cell, serial, output):
    policy=json.loads(Path('data/model-registry/splits/a123-26650-aging-v1-v2.json').read_text())
    if policy['model_id']!=MODEL or cell not in policy['fit']:
        raise ValueError('Sealed or incompatible cell')
    manifest=json.loads((ROOT/'source-manifest.json').read_text())
    entry=next(r for r in manifest['files'] if r['path'].endswith(cell+'.zip'))
    archive=ROOT/entry['path']
    if entry['status']!='verified' or digest(archive)!=entry['sha256']:
        raise ValueError('Unverified archive')
    rows=[]
    with ZipFile(archive) as z:
        for suffix in ('HPPC','Cap_1Ca','Cap_1Cb'):
            names=[n for n in z.namelist() if n.startswith(cell+'/Cycle 0/') and n.endswith(serial+'_'+suffix+'.mat')]
            if len(names)!=1:raise ValueError('Ambiguous fresh member')
            name=names[0];path=output/'inputs'/cell/Path(name).name
            path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(z.read(name))
            a=load(path)
            source_q=a['ah']-a['ah'][0]
            a['ah']=np.r_[0.,np.cumsum(np.diff(a['time'])*a['current'][1:])/3600]
            a.update(counter_max_error_ah=float(max(abs(a['ah']-source_q))),
                     archive=str(archive),archive_sha256=entry['sha256'],member=name,
                     current_interpolation='right_hold')
            if a['counter_max_error_ah']>.01:raise ValueError('Unclosed input charge')
            rows.append(row(cell+'/'+suffix,a,family=suffix))
    return rows


def rest_seed(trace,capacity):
    """OCV initialization from >=100 s rests; isotonic TRAINING seed only."""
    t=trace['time'];rest=abs(trace['current'])<.01
    edges=np.r_[0,np.flatnonzero(np.diff(rest))+1,len(t)]
    points=[]
    for start,end in zip(edges[:-1],edges[1:]):
        if rest[start] and t[end-1]-t[start]>=100:
            points.append((1+trace['ah'][end-1]/capacity,trace['voltage'][end-1]))
    if len(points)<10:raise ValueError('Insufficient resting SOC support')
    p=np.array(sorted(points));v=isotonic_regression(p[:,1]).x
    return np.interp(SOC,p[:,0],v),p.tolist()


def run(output):
    output.mkdir(parents=True,exist_ok=False)
    for name in ('a123_electrical.py','multi_rc.py','characterization.py','polarization.py','electrical_campaign.py'):
        (output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    identity=Path('data/model-registry/a123-anr26650m1b-identity-v2.json')
    save(output/'plan.json',dict(model_id=MODEL,geometry='cylinder_26650',identity=str(identity),
        identity_sha256=digest(identity),training='95k Cycle0 951 HPPC + 1Ca',
        development='95k 1Cb and other 300k fresh 950 cell; not final validation',
        final_validation_opened=False,capacity_axis='Fixed rated 2.5 Ah, not a measured C/20 capacity',
        initial_state='SOC1 and unpolarized RC at first sample; full integrated current thereafter',
        seed='New electrical component: measured training rest OCV; compatible same-model aging retained separately',
        native_installed=False,thermal_qualification=False))
    status=dict(kind='electrical',model=MODEL,run=output.name,status='running',cases=[],
                stage='Fresh HPPC and CC; passive RC and integrated charge',holdout='206k whole cell sealed')
    save(output/'status.json',status)
    link=Path('data/calibration/model-electrical-live/status.json');temp=link.with_name('status.a123.tmp')
    temp.unlink(missing_ok=True);temp.symlink_to((output/'status.json').resolve());temp.replace(link)
    original=extract('95k km case','951',output)
    training=[r for r in original if r['family']!='Cap_1Cb']
    for r in training:r['weight']=.5
    ocv,points=rest_seed(training[0]['trace'],2.5)
    seed=dict(c20_discharge_capacity_ah=2.5,capacity_axis_kind='rated; not measured C/20',
              soc=SOC.tolist(),ocv_v=ocv.tolist(),r0_ohm=[.01]*len(SOC),r1_ohm=.005,tau_s=30.)
    save(output/'seed.json',dict(parameters=seed,original_rest_points=points))
    model=solve(training,seed,constrain_monotonic=True)
    model.update(model_id=MODEL,geometry='cylinder_26650',qualification='candidate',native_installed=False,
        temperature_c=25.,capacity_axis_kind='rated 2.5Ah; c20 field is legacy evaluator key only',
        limits=['Initial SOC/RC boundary assumed, not measured internal state',
                'No thermal or native qualification; chamber is not the FSRI fixture',
                '206k physical cell sealed; 300k is development only',
                'Passive RC fit does not identify LFP hysteresis'],
        source_plan=str(output/'plan.json'),source_plan_sha256=digest(output/'plan.json'))
    save(output/'frozen-candidate.json',model)
    checks=[r for r in original if r['family']=='Cap_1Cb']+extract('300k km case','950',output)
    report=[]
    for split,collection in (('fit',training),('development_check',checks)):
        for r in collection:
            a=r['trace'];metrics,v=evaluate(model,a)
            metrics.update(id=r['id'],split=split,counter_max_error_ah=a['counter_max_error_ah'],
                           observed_temperature_c=[float(min(a['temperature_c'])),float(max(a['temperature_c']))])
            report.append(metrics)
            ids=np.unique(np.linspace(0,len(v)-1,min(1800,len(v))).astype(int))
            status['cases'].append(dict(id=r['id'],split=split,time_s=a['time'][ids].tolist(),
                measured_voltage_v=a['voltage'][ids].tolist(),predicted_voltage_v=v[ids].tolist(),
                voltage_rmse_v=metrics['voltage_rmse_v']))
    save(output/'report.json',report)
    status.update(status='candidate evaluated',assessment='Frozen before other-cell check; no final or thermal qualification')
    save(output/'status.json',status)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path)
    run(p.parse_args().output)
