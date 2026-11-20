"""A123 nominal-exposure capacity refinement; raw exposure gaps remain explicit."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from .sources import save,digest


def response(p,q,current):
    x=np.asarray(q)/1000*(current/7.)**p[4]
    return np.exp(-np.exp(p[0])*(-np.expm1(-x/np.exp(p[1])))-(x/np.exp(p[2]))**p[3])


def run(prior_path,output):
    output.mkdir(parents=True,exist_ok=False);prior=json.loads(prior_path.read_text());prior=prior.get('parameters',prior)
    obs_path=Path(prior['source_observations']);obs=json.loads(obs_path.read_text());identity=json.loads(Path(prior['identity_evidence']).read_text())
    if obs['final_validation_opened'] or obs['model_id']!=prior['model_id']:raise ValueError('Compatible training data required')
    rows=[]
    for r in obs['cases']:
        if r['split']!='fit':raise ValueError('Only training references')
        nominal=identity['nominal_protocol_inputs'];q=np.array(r['wltp_repetitions'])*nominal['positive_charge_per_wltp_ah'][r['id']]
        rows.append(dict(r,q=q,current=nominal['current_rms_a'][r['id']],y=np.array(r['capacity_ah'])/r['capacity_ah'][0]))
    (output/'source.py').write_bytes(Path(__file__).read_bytes())
    save(output/'plan.json',dict(prior=str(prior_path),sha256=digest(prior_path),source=str(obs_path),source_sha256=digest(obs_path),
        input='Published nominal positive charge per drive; raw lifetime gaps not repaired',
        selection='Every third training reference held out before full refit',final_cells_opened=False))
    initial=np.array([np.log(.01),np.log(1.),-np.log(prior['a'])/prior['power'],prior['power'],prior['b']/prior['power']])
    def fit(full,start):
        def residual(p):
            values=[]
            for r in rows:
                index=np.arange(len(r['q']));mask=(index>0)&(True if full else index%3!=2)
                values.append((response(p,r['q'],r['current'])[mask]-r['y'][mask])/np.sqrt(mask.sum()))
            return np.concatenate(values)
        result=least_squares(residual,start,bounds=([-12.,-8.,-3.,1.,0.],[0.,8.,10.,8.,10.]),jac='cs',max_nfev=2000)
        if not result.success:raise ValueError('Refinement did not converge')
        return result.x
    p=fit(False,initial);new=[];old=[]
    for r in rows:
        mask=np.arange(len(r['q']))%3==2;new.append(np.mean((response(p,r['q'],r['current'])[mask]-r['y'][mask])**2))
        baseline=np.exp(-prior['a']*(r['current']/7)**prior['b']*(r['q']/1000)**prior['power']);old.append(np.mean((baseline[mask]-r['y'][mask])**2))
    selection=dict(withheld_training_rmse_fraction=float(np.sqrt(np.mean(new))),previous_full_fit_at_same_points=float(np.sqrt(np.mean(old))))
    p=fit(True,p);report={};curves=[]
    for r in rows:
        v=response(p,r['q'],r['current'])*r['capacity_ah'][0];e=(v-r['capacity_ah'])/r['capacity_ah'][0]
        report[r['id']]=dict(rmse_fraction=float(np.sqrt(np.mean(e*e))),max_abs_fraction=float(max(abs(e))),split='fit')
        curves.append(dict(id=r['id'],split='fit',cycle_count=r['wltp_repetitions'],measured_capacity_ah=r['capacity_ah'],predicted_capacity_ah=v.tolist(),rmse_fraction=report[r['id']]['rmse_fraction']))
    model=dict(prior,parameters=p.tolist(),family='saturating_plus_accelerating_nominal_exposure',
        equation='C/C0=exp[-exp(p0)*(1-exp(-x/exp(p1)))-(x/exp(p2))^p3]; x=(Qnominal/1000Ah)*(Irms/7A)^p4',
        retained_prior=str(prior_path),retained_prior_sha256=digest(prior_path),selection=selection,
        qualification='candidate',native_installed=False)
    for key in ('a','b','power'):model.pop(key,None)
    save(output/'frozen-candidate.json',model);save(output/'report.json',report)
    save(output/'status.json',dict(kind='cycle_aging',model=model['model_id'],run=output.name,status='nominal exposure candidate complete',stage='Slow saturating and accelerating capacity loss',cases=curves,holdout='206k physical cell sealed'))
    print(json.dumps(dict(selection=selection,parameters=p.tolist(),cases=report)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('prior',type=Path);p.add_argument('output',type=Path);a=p.parse_args();run(a.prior,a.output)
