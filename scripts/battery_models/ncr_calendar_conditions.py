"""Condition-specific retained calendar family; no temperature extrapolation."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .sources import digest, save


def predict(p, case, epsilon):
    t=np.array([r['days'] for r in case['references']])/365
    q=np.array([r['positive_nominal_charges'] for r in case['references']])
    return np.exp(-np.exp(p[0])*np.sqrt(t)-np.exp(p[1])*t**p[2]-epsilon*q)


def run(prior_folder, output):
    prior_path=prior_folder/'frozen-candidate.json';prior=json.loads(prior_path.read_text())
    cases=[]
    for row in json.loads((prior_folder/'plan.json').read_text())['inputs']:
        path=Path(row['path'])
        if digest(path)!=row['sha256']:raise ValueError('Prepared source changed')
        c=json.loads(path.read_text())
        if c['split'] not in ('fit','development_check'):raise ValueError('Final cell refused')
        cases.append(c)
    output.mkdir(parents=True,exist_ok=False);(output/'source.py').write_bytes(Path(__file__).read_bytes())
    global_p=np.asarray(prior['parameters']);epsilon=prior['epsilon'];models={};reports={};curves=[]
    for protocol in sorted({c['protocol'] for c in cases}):
        training=[c for c in cases if c['protocol']==protocol and c['split']=='fit']
        cfg=training[0]['condition'];s=cfg['soc_mean']-.5;x=1000*(1/298.15-1/(cfg['temperature_c']+273.15))
        initial=np.array([global_p[0]+global_p[1]*x+global_p[2]*s,
                          global_p[3]+global_p[4]*x+global_p[5]*s,global_p[6]])
        def fit(full, start):
            def residual(p):
                result=[]
                for c in training:
                    y=np.asarray([r['capacity_ah'] for r in c['references']]);n=np.arange(len(y))
                    mask=(n>0) & (np.ones(len(n),bool) if full else n%3!=2)
                    result.append((predict(p,c,epsilon)[mask]-y[mask]/y[0])/np.sqrt(mask.sum()))
                return np.concatenate(result)
            r=least_squares(residual,start,bounds=([-25.,-25.,1.],[5.,5.,6.]),jac='cs',max_nfev=1000)
            if not r.success:raise ValueError('Condition fit did not converge')
            return r.x
        p=fit(False,initial);checks=[]
        for c in training:
            y=np.asarray([r['capacity_ah'] for r in c['references']]);mask=np.arange(len(y))%3==2
            checks.extend((predict(p,c,epsilon)[mask]-y[mask]/y[0]).tolist())
        p=fit(True,p)
        models[protocol]=dict(condition=cfg,parameters=p.tolist(),epsilon=epsilon,training_cells=[c['id'] for c in training],
                              withheld_training_rmse_fraction=float(np.sqrt(np.mean(np.asarray(checks)**2))))
        # Parameters are fixed before scoring another physical cell.
        for c in [c for c in cases if c['protocol']==protocol]:
            y=np.asarray([r['capacity_ah'] for r in c['references']]);v=y[0]*predict(p,c,epsilon);e=(v-y)/y[0]
            gain=(y-np.minimum.accumulate(y))/y[0]
            reports[c['id']]=dict(split=c['split'],protocol=protocol,rmse_fraction=float(np.sqrt(np.mean(e*e))),
                max_abs_fraction=float(abs(e).max()),monotone_max_error_lower_bound_fraction=float(gain.max()/2))
            curves.append(dict(id=c['id']+' / '+protocol,split=c['split'],days=[r['days'] for r in c['references']],
                measured_capacity_ah=y.tolist(),predicted_capacity_ah=v.tolist(),rmse_fraction=reports[c['id']]['rmse_fraction']))
    profile=dict(model_id='panasonic-ncr18650b',qualification='candidate',native_installed=False,
        equation='C/C0=exp[-exp(p0)*sqrt(days/365)-exp(p1)*(days/365)^p2-epsilon*Npositive]',
        conditions=models,retained_prior=str(prior_path),retained_prior_sha256=digest(prior_path),
        license=prior['license'],attribution=prior['attribution'],
        limits=['Separate total protocol losses, including repeated characterization; not a universal material law',
                'No interpolation to other temperatures, SOC schedules, or independent addition of cycle/calendar aging',
                'Capacity recovery in observations is preserved; an irreversible monotone law cannot reproduce every rebound',
                'Other-cell checks are development only; final cells remain sealed'])
    save(output/'frozen-candidate.json',profile);save(output/'report.json',reports)
    save(output/'status.json',dict(kind='calendar_capacity',model=profile['model_id'],run=output.name,status='condition fits complete',
        stage='Seven separate storage conditions; total protocol loss',holdout='Final cells excluded',
        assessment='Same retained positive two-rate family; measured rebounds not clipped or omitted',cases=curves))
    print(json.dumps(reports,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('prior_folder',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();run(a.prior_folder,a.output)
