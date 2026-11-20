"""NCR18650B fixed-protocol capacity vs positive charge, including checkups."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from .sources import digest,save
from .ncr18650b import CONDITIONS


def run(series,output,protocol='L03',seed_path=Path('examples/battery-models/panasonic-ncr18650b-l03-aging-v1.json')):
    if protocol not in CONDITIONS or CONDITIONS[protocol]['kind'] not in ('cycling','cycling_sequence'):
        raise ValueError('Explicit mapped cycling protocol required')
    output.mkdir(parents=True,exist_ok=False)
    (output/'source.py').write_text(Path(__file__).read_text())
    manifest=json.loads((series/'manifest.json').read_text())
    cases=[]
    for row in manifest['cases']:
        if row['protocol']!=protocol:continue
        if row['split']=='final_validation':raise ValueError('Final cell cannot enter calibration')
        path=series/(row['id']+'.json')
        if 'derived_sha256' in row and digest(path)!=row['derived_sha256']:raise ValueError('Prepared case changed')
        cases.append(json.loads(path.read_text()))
    train=[c for c in cases if c['split']=='fit']
    if not train:raise ValueError('No training cell for '+protocol)
    if any(c['model_id']!='panasonic-ncr18650b' or c['split']=='final_validation' for c in cases):
        raise ValueError('Wrong model or final target in calibration input')
    seed=json.loads(seed_path.read_text());seed=seed.get('parameters',seed)
    if seed.get('model_id','panasonic-ncr18650b')!='panasonic-ncr18650b':raise ValueError('Incompatible cell seed')
    def predict(p,c):
        q=np.array([r['positive_nominal_charges'] for r in c['references']])
        return np.exp(-np.exp(p[0])*(q/1000)**p[1])
    def residual(p):
        parts=[]
        for c in train:
            y=np.array([r['capacity_ah'] for r in c['references']]);parts.append((predict(p,c)[1:]-y[1:]/y[0])/np.sqrt(len(y)-1))
        return np.concatenate(parts)
    fit=least_squares(residual,[np.log(seed['a']),seed['power']],bounds=([-12.,.1],[2.,6.]),jac='cs',max_nfev=1000)
    if not fit.success:raise ValueError(protocol+' fit failed')
    report={};curves=[]
    for c in cases:
        y=np.array([r['capacity_ah'] for r in c['references']]);pred=predict(fit.x,c)*y[0];err=(pred-y)/y[0]
        report[c['id']]=dict(split=c['split'],rmse_fraction=float(np.sqrt(np.mean(err**2))),max_abs_fraction=float(np.max(abs(err))))
        curves.append(dict(id=c['id']+' / '+protocol,split=c['split'],days=[r['days'] for r in c['references']],
            measured_capacity_ah=y.tolist(),predicted_capacity_ah=pred.tolist(),rmse_fraction=report[c['id']]['rmse_fraction']))
    profile=dict(model_id='panasonic-ncr18650b',qualification='candidate',native_installed=False,protocol=protocol,
        condition=train[0]['condition'],nominal_capacity_ah=3.25,
        equation='C/C0=exp[-a*(Npositive/1000)^power]; Npositive=measured positive Ah/3.25 Ah',
        a=float(np.exp(fit.x[0])),power=float(fit.x[1]),source_series=str(series),source_manifest_sha256=digest(series/'manifest.json'),
        retained_seed=str(seed_path),retained_seed_sha256=digest(seed_path),seed_use='Numerical initialization only; no claim of cross-protocol qualification',
        training_cells=[c['id'] for c in train],development_cells=[c['id'] for c in cases if c['split']!='fit'],final_validation_opened=False,
        source_url='https://doi.org/10.5281/zenodo.7896429',license='CC-BY-4.0',
        limits=['Total protocol aging includes calendar and reference tests; never add an independent calendar loss to this fit',
                'Only the declared fixed protocol; no cross-condition material law inferred',
                'Capacity is second full ~1C discharge at RTP25; no native microscopic R1 identification'])
    save(output/'frozen-candidate.json',profile);save(output/'report.json',report)
    save(output/'status.json',dict(kind='calendar_capacity',model=profile['model_id'],run=output.name,status=protocol+' first pass complete',
        stage='Capacity aging vs measured positive charge; plotted on physical days',holdout='Whole final cells sealed',
        assessment=(f'{len(train)} training cells; '
                    f'{len(cases)-len(train)} development cells evaluated without refit; '
                    'final validation not opened'),cases=curves))
    (output/'source.py').write_text(Path(__file__).read_text())
    print(json.dumps(dict(parameters=profile,report=report),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('series',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--protocol',default='L03');p.add_argument('--seed',type=Path,default=Path('examples/battery-models/panasonic-ncr18650b-l03-aging-v1.json'))
    a=p.parse_args();run(a.series,a.output,a.protocol,a.seed)
