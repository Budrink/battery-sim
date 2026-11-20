"""Separate slow and accelerating capacity loss on the same six NCR18650B series."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from .ncr18650b_aging import response as single_response
from .sources import digest,save


def response(p,case):
    cfg=case['condition'];s=cfg['soc_mean']-.5;x=1000*(1/298.15-1/(cfg['temperature_c']+273.15))
    t=np.asarray([r['days']/365 for r in case['references']]);q=np.asarray([r['positive_nominal_charges'] for r in case['references']])
    slow=np.exp(p[0]+p[1]*x+p[2]*s)*np.sqrt(t)
    growth=np.exp(p[3]+p[4]*x+p[5]*s)*t**p[6]
    return np.exp(-slow-growth-np.exp(p[7])*q)


def fit(cases,initial,mask_rule):
    def residual(p):
        parts=[]
        for c in cases:
            y=np.asarray([r['capacity_ah'] for r in c['references']]);mask=mask_rule(np.arange(len(y)));mask[0]=False
            parts.append((response(p,c)[mask]-y[mask]/y[0])/np.sqrt(mask.sum()))
        return np.concatenate(parts)
    results=[]
    for power in (initial[6],3.,4.):
        seed=initial.copy();seed[6]=power
        r=least_squares(residual,seed,bounds=([-15.,0.,0.,-15.,0.,0.,1.,-20.],[1.,15.,15.,2.,15.,15.,6.,-5.]),
                        jac='cs',x_scale='jac',max_nfev=4000,ftol=1e-10,xtol=1e-10,gtol=1e-10)
        results.append(r)
    good=[r for r in results if r.success]
    if not good:raise ValueError('No converged two-rate candidate')
    best=min(good,key=lambda r:r.cost)
    return best.x,[dict(success=bool(r.success),cost=float(r.cost),evaluations=r.nfev,parameters=r.x.tolist()) for r in results]


def run(prior_path,output):
    prior=json.loads(prior_path.read_text());series=Path(prior['source_series'])
    output.mkdir(parents=True,exist_ok=False)
    (output/'source.py').write_text(Path(__file__).read_text())
    rows=json.loads((series/'manifest.json').read_text())['cases']
    cases=[json.loads((series/(r['id']+'.json')).read_text()) for r in rows]
    calendar=[c for c in cases if c['condition']['kind']=='calendar_with_characterization']
    train=[c for c in calendar if c['split']=='fit']
    old=np.asarray(prior['parameters']);s=np.array([c['condition']['soc_mean']-.5 for c in train])
    b0,bs=np.linalg.lstsq(np.c_[np.ones(len(s)),s],old[0]+old[2]*s+old[3]*s*s,rcond=None)[0]
    initial=np.array([-6.,old[1]/2,1.,b0,old[1],max(0.,bs),max(1.,old[4]),old[5]])
    candidate,search=fit(train,initial,lambda k:k%3!=2)
    errors=[]
    for c in train:
        y=np.array([r['capacity_ah'] for r in c['references']]);mask=np.arange(len(y))%3==2
        errors.append(np.mean((response(candidate,c)[mask]-y[mask]/y[0])**2))
    selection_score=float(np.sqrt(np.mean(errors)))
    old_report=json.loads((prior_path.parent/'report.json').read_text())
    baseline_score=min(r['missing_fit_points_rmse_fraction'] for r in old_report['selection'])
    if selection_score>=baseline_score:
        save(output/'rejected-candidate.json',dict(parameters=candidate.tolist(),score=selection_score,baseline=baseline_score,search=search))
        raise ValueError('Additional rate did not improve internal fit-point check')
    p,full_search=fit(train,candidate,lambda k:np.ones(len(k),dtype=bool))
    reports={};curves=[]
    for c in calendar:
        y=np.array([r['capacity_ah'] for r in c['references']]);pred=response(p,c)*y[0];error=(pred-y)/y[0]
        baseline=single_response(old,c,prior['with_checkup_charge'])*y[0]
        reports[c['id']]=dict(protocol=c['protocol'],split=c['split'],rmse_fraction=float(np.sqrt(np.mean(error**2))),
            max_abs_fraction=float(np.max(abs(error))),baseline_rmse_fraction=float(np.sqrt(np.mean(((baseline-y)/y[0])**2))))
        curves.append(dict(id=c['id']+' / '+c['protocol'],split=c['split'],days=[r['days'] for r in c['references']],
            measured_capacity_ah=y.tolist(),predicted_capacity_ah=pred.tolist(),rmse_fraction=reports[c['id']]['rmse_fraction']))
    profile=dict(prior,parameters=p.tolist(),family='sqrt_plus_power',
        equation='C/C0=exp[-exp(p0+p1*X+p2*S)*sqrt(days/365)-exp(p3+p4*X+p5*S)*(days/365)^p6-exp(p7)*Qpositive/3.25Ah]; X=1000*(1/298.15-1/T_K), S=SOC_fraction-0.5',
        retained_prior=str(prior_path),retained_prior_sha256=digest(prior_path),epsilon=float(np.exp(p[7])),
        apparent_activation_energies_j_mol=[float(p[k]*1000*8.314462618) for k in (1,4)])
    profile.pop('apparent_activation_energy_j_mol',None)
    save(output/'frozen-candidate.json',profile)
    save(output/'report.json',dict(cases=reports,internal_missing_fit_points_rmse_fraction=selection_score,
        baseline_internal_score=baseline_score,search=search,full_search=full_search))
    save(output/'status.json',dict(kind='calendar_capacity',model=profile['model_id'],run=output.name,status='two-rate calendar first pass complete',
        stage='Slow and accelerating loss; six nominal storage conditions',holdout='37 whole final cells remain sealed',
        assessment='Whole development cell excluded from fitting; calendar/checkup identifiability remains limited',cases=curves))
    print(json.dumps(dict(parameters=p.tolist(),selection_score=selection_score,baseline_score=baseline_score,cases=reports),indent=2))


def check(profile_path,series,output):
    """Score additional whole development cells without calling an optimizer."""
    output.mkdir(parents=True,exist_ok=False)
    profile=json.loads(profile_path.read_text());p=np.asarray(profile['parameters'])
    reports={};curves=[];inputs=[]
    for folder in series:
        manifest=json.loads((folder/'manifest.json').read_text())
        for row in manifest['cases']:
            if row['split']!='development_check':continue
            path=folder/(row['id']+'.json');c=json.loads(path.read_text())
            if c['condition']['kind']!='calendar_with_characterization':continue
            if c['id'] in profile['training_cells'] or c['id'] in reports:
                raise ValueError('Repeated/training cell in development check')
            inputs.append(dict(path=str(path),sha256=digest(path),raw_sha256=c['source_sha256']))
            y=np.array([r['capacity_ah'] for r in c['references']]);pred=response(p,c)*y[0];err=(pred-y)/y[0]
            reports[c['id']]=dict(protocol=c['protocol'],rmse_fraction=float(np.sqrt(np.mean(err**2))),
                max_abs_fraction=float(np.max(abs(err))),last_measured_ah=float(y[-1]),last_predicted_ah=float(pred[-1]))
            curves.append(dict(id=c['id']+' / '+c['protocol'],split='development physical cell; unchanged parameters',
                days=[r['days'] for r in c['references']],measured_capacity_ah=y.tolist(),predicted_capacity_ah=pred.tolist(),
                rmse_fraction=reports[c['id']]['rmse_fraction']))
    save(output/'report.json',dict(cases=reports,profile=str(profile_path),profile_sha256=digest(profile_path),inputs=inputs,
        parameters_refitted=False,final_validation_opened=False))
    save(output/'status.json',dict(kind='calendar_capacity',model=profile['model_id'],run=output.name,status='development checks complete',
        stage='Frozen six-condition calendar law on other physical cells',holdout='37 final physical cells remain sealed',
        assessment='No refit; worst conditions remain visible and unqualified',cases=curves))
    (output/'source.py').write_text(Path(__file__).read_text())
    print(json.dumps(reports,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('prior',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--check-series',nargs='+',type=Path)
    args=parser.parse_args()
    if args.check_series:check(args.prior,args.check_series,args.output)
    else:run(args.prior,args.output)
