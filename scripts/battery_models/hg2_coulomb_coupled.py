"""Charge deficit coupled to retained capacity degradation, with EOC clocks.

L=b*Q+a*3Ah*D+k*integral(D^2 dt_days). Coefficients describe net unreturned
charge, not identified side-reaction enthalpy or microscopic material loss.
"""
import argparse
import csv
import io
import json
from pathlib import Path
import zipfile
import numpy as np
from scipy.optimize import least_squares
from scripts.hg2.analytic_aging import predict as retention
from .hg2_coulomb_efficiency import features
from .sources import save,digest


def enrich(c,capacity_model,archive):
    with archive.open('cell_eocv2_'+c['id']+'.csv') as f:
        rows=list(csv.DictReader(io.TextIOWrapper(f),delimiter=';'))
    times=np.array([float(r['timestamp_s']) for r in rows]);q=np.array([float(r['total_q_chg_sum_Ah']) for r in rows])
    t0=c['timestamp_s'][0];t1=c['timestamp_s'][-1]
    if np.any(np.diff(times)<=0) or np.any(np.diff(q)<0):raise ValueError('Invalid EOC input clock/counter')
    if not np.any(times==t0) or not np.any(times==t1):raise ValueError('Reference checkup missing in EOC')
    mask=(times>=t0)&(times<=t1);times=times[mask];q=q[mask];q-=q[0]
    damage=1-retention(capacity_model,c,q=q/3)
    clock=np.r_[0.,np.cumsum(np.diff(times)*(damage[:-1]**2+damage[1:]**2)/(2*86400))]
    c=dict(c,predicted_damage=np.interp(c['timestamp_s'],times,damage),leak_clock_days=np.interp(c['timestamp_s'],times,clock),
           clock_source_rows=len(times),clock_max_step_s=float(np.max(np.diff(times))))
    return c


def predict(parameters,c):
    p=np.asarray(parameters);f=features(c['configuration'])
    b=np.exp(f@p[:6]);a=np.exp(f@p[6:12]);k=np.exp(f@p[12:18])
    return b*np.asarray(c['accepted_charge_ah'])+a*3*np.asarray(c['predicted_damage'])+k*np.asarray(c['leak_clock_days'])


def fit(cases,masks,penalty,initial):
    slopes=np.array([i for i in range(18) if i%6])
    lower=np.r_[-16.,np.full(5,-4.),-10.,np.full(5,-4.),-16.,np.full(5,-4.)]
    upper=np.r_[-2.,np.full(5,4.),3.,np.full(5,4.),2.,np.full(5,4.)]
    def residual(p):
        values=[]
        for c in cases:
            m=masks[c['id']]
            values.append((predict(p,c)[m]-np.asarray(c['charge_imbalance_ah'])[m])/(3*np.sqrt(m.sum())))
        return np.r_[np.concatenate(values),penalty*p[slopes]]
    result=least_squares(residual,initial,bounds=(lower,upper),jac='cs',loss='soft_l1',f_scale=.05,
                         max_nfev=500,ftol=1e-9,xtol=1e-9,gtol=1e-9,x_scale='jac')
    return dict(parameters=result.x.tolist(),penalty=penalty,optimizer_success=bool(result.success),evaluations=result.nfev)


def score(model,cases,masks=None):
    reports={}
    for c in cases:
        q=np.asarray(c['accepted_charge_ah']);m=q>0 if masks is None else masks[c['id']]
        if not m.any():continue
        pred=predict(model['parameters'],c);error=pred-np.asarray(c['charge_imbalance_ah'])
        reports[c['id']]=dict(split=c['split'],rmse_ah=float(np.sqrt(np.mean(error[m]**2))),max_abs_ah=float(np.max(abs(error[m]))),
                              measured_final_ah=c['charge_imbalance_ah'][-1],predicted_final_ah=float(pred[-1]))
    return reports


def run(source,prior_path,output):
    output.mkdir(parents=True,exist_ok=False)
    prior=json.loads(prior_path.read_text());data=json.loads(source.read_text())
    selected_path=Path('examples/battery-models/lg-inr18650hg2-v1.json');selected=json.loads(selected_path.read_text())
    capacity_model=selected['aging']['warm_cycling']['coefficients']
    archive_path=Path('data/experiments/hg2-kit-v2/raw/cell_eocv2.zip')
    (output/'source.py').write_text(Path(__file__).read_text())
    status=dict(kind='charge_balance',run=output.name,model='lg-inr18650hg2',status='running',cases=[],
                stage='Charge deficit tied to predicted degradation; fit cells only',holdout='Previously viewed development cases excluded from fit and model selection; final files sealed')
    save(output/'status.json',status)
    with zipfile.ZipFile(archive_path) as archive:
        cases=[enrich(dict(c,id=name),capacity_model,archive) for name,c in data['cases'].items()]
    save(output/'exposure.json',{c['id']:dict(predicted_damage=c['predicted_damage'].tolist(),leak_clock_days=c['leak_clock_days'].tolist(),
          clock_source_rows=c['clock_source_rows'],clock_max_step_s=c['clock_max_step_s']) for c in cases})
    train=[c for c in cases if c['split']=='fit']
    masks={c['id']:(np.arange(len(c['accepted_charge_ah']))%3!=2)&(np.asarray(c['accepted_charge_ah'])>0) for c in train}
    check={c['id']:(np.arange(len(c['accepted_charge_ah']))%3==2) for c in train}
    base=np.asarray(prior['parameters'][:6] if prior['family']=='linear' else prior['parameters'][6:12])
    initial=np.r_[base,np.log(.5),np.zeros(5),np.log(.01),np.zeros(5)]
    choices=[];best=None
    for penalty in (.005,.02,.08):
        m=fit(train,masks,penalty,initial);r=score(m,train,check)
        value=float(np.median([v['rmse_ah'] for v in r.values()]))
        choices.append(dict(penalty=penalty,fit_missing_median_rmse_ah=value,optimizer_success=m['optimizer_success']))
        save(output/'selection.json',choices);print(choices[-1],flush=True)
        if m['optimizer_success'] and (best is None or value<best[0]):best=(value,m)
    if best is None:raise ValueError('No converged coupled coulomb model')
    masks={c['id']:np.asarray(c['accepted_charge_ah'])>0 for c in train}
    model=fit(train,masks,best[1]['penalty'],np.asarray(best[1]['parameters']))
    if not model['optimizer_success']:raise ValueError('Final coupled fit failed')
    model.update(model_id='lg-inr18650hg2',qualification='candidate',native_installed=False,
        source=str(source),source_sha256=digest(source),retained_prior=str(prior_path),retained_prior_sha256=digest(prior_path),
        retained_capacity_profile=str(selected_path),retained_capacity_sha256=digest(selected_path),eoc_archive_sha256=digest(archive_path),
        family='charge_damage_leak',equation='L=b(F)*Q+a(F)*3Ah*D+k(F)*integral(D^2 dt_days), coefficients positive via exp(F*p)',
        parameter_layout='b:6, a:6, k:6; F=[1,T,c,d,l,u] as in retained fixed-protocol HG2 laws',
        degradation='D is predicted from retained capacity law using EOC cumulative positive Ah/3Ah; no observed capacity loss used',
        scope='Warm KIT fixed-protocol charge deficit between same empty RT checkup branch; source-conditioned clock',
        selection='Median every-third fit-observation error; soft_l1 retains all observations; no development model selection',
        training_cells=[c['id'] for c in train],final_validation_opened=False,
        limits=['Net charge-deficit observation; no identified irreversible chemistry/enthalpy',
                'Cell-specific anomalous late loss and negative counter increments remain reported',
                'No calendar capacity term added, and capacity loss must not also be subtracted from charge inventory',
                'Complete charge/energy coupling remains unqualified until electrical input and side-energy budgets are established'])
    reports=score(model,cases);aggregate={}
    for split in sorted({c['split'] for c in cases}):
        r=[v for v in reports.values() if v['split']==split]
        aggregate[split]=dict(median_rmse_ah=float(np.median([v['rmse_ah'] for v in r])),mean_rmse_ah=float(np.mean([v['rmse_ah'] for v in r])),worst_rmse_ah=max(v['rmse_ah'] for v in r))
    curves=[dict(id=c['id'],split=c['split'],accepted_charge_ah=c['accepted_charge_ah'],measured_loss_ah=c['charge_imbalance_ah'],
                 predicted_loss_ah=predict(model['parameters'],c).tolist(),rmse_ah=reports[c['id']]['rmse_ah']) for c in cases]
    save(output/'frozen-candidate.json',model);save(output/'report.json',dict(cases=reports,aggregate=aggregate))
    status.update(status='candidate fit complete',cases=curves,assessment='Loss tied to predicted capacity degradation; observed capacity targets do not feed charge prediction')
    save(output/'status.json',status);print(json.dumps(aggregate,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','prior','output'):p.add_argument(key,type=Path)
    a=p.parse_args();run(a.source,a.prior,a.output)
