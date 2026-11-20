"""Conditional NCR18650B calendar-series law with explicit checkup exposure.

No microscopic reaction stock is inferred. Source chamber settings determine
the conditioning domain; elapsed age includes the repeated reference protocols.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from .sources import digest,save


def response(p, case, with_charge):
    cfg=case['condition'];t=np.asarray([r['days'] for r in case['references']])
    q=np.asarray([r['positive_nominal_charges'] for r in case['references']])
    s=cfg['soc_mean']-.5;kelvin=cfg['temperature_c']+273.15
    rate=np.exp(p[0]+p[1]*(1/298.15-1/kelvin)*1000+p[2]*s+p[3]*s*s)
    hazard=rate*(t/365.)**p[4]
    if with_charge:hazard=hazard+np.exp(p[5])*q
    return np.exp(-hazard)


def fit(cases,with_charge,mask_rule,initial=None):
    if initial is None:initial=np.array([np.log(.05),5.,3.,2.,1.,np.log(.00005)])
    def residual(p):
        parts=[]
        for c in cases:
            y=np.asarray([r['capacity_ah'] for r in c['references']]);mask=mask_rule(np.arange(len(y)))
            mask[0]=False
            parts.append((response(p,c,with_charge)[mask]-y[mask]/y[0])/np.sqrt(mask.sum()))
        return np.concatenate(parts)
    active=6 if with_charge else 5
    result=least_squares(residual,initial[:active],
        bounds=([-12.,0.,-8.,-15.,.2,-20.][:active],[2.,15.,15.,15.,4.,-5.][:active]),
        jac='cs',x_scale='jac',max_nfev=2500,ftol=1e-9,xtol=1e-9,gtol=1e-9)
    if not result.success:raise ValueError('Calendar optimizer failed')
    return result.x if with_charge else np.r_[result.x,-20.]


def run(series, output):
    output.mkdir(parents=True,exist_ok=False)
    (output/'source.py').write_text(Path(__file__).read_text())
    manifest=json.loads((series/'manifest.json').read_text())
    cases=[json.loads((series/(row['id']+'.json')).read_text()) for row in manifest['cases']]
    calendar=[c for c in cases if c['condition']['kind']=='calendar_with_characterization']
    train=[c for c in calendar if c['split']=='fit']
    if len(train)<6:raise ValueError('Six registered calendar conditions required')
    history=[];choice=None
    for with_charge in (False,True):
        p=fit(train,with_charge,lambda n:n%3!=2)
        errors=[]
        for c in train:
            y=np.array([r['capacity_ah'] for r in c['references']]);mask=np.arange(len(y))%3==2
            errors.append(float(np.mean((response(p,c,with_charge)[mask]-y[mask]/y[0])**2)))
        score=float(np.sqrt(np.mean(errors)))
        history.append(dict(with_checkup_charge=with_charge,missing_fit_points_rmse_fraction=score,parameters=p.tolist()))
        if choice is None or score<choice[0]:choice=score,with_charge,p
    _,with_charge,seed=choice
    p=fit(train,with_charge,lambda n:np.ones(len(n),dtype=bool),seed)
    reports={};curves=[]
    for c in calendar:
        y=np.array([r['capacity_ah'] for r in c['references']]);pred=response(p,c,with_charge)*y[0]
        error=(pred-y)/y[0];rmse=float(np.sqrt(np.mean(error**2)))
        reports[c['id']]=dict(protocol=c['protocol'],split=c['split'],rmse_fraction=rmse,
            max_abs_fraction=float(np.max(abs(error))),initial_ah=float(y[0]),last_measured_ah=float(y[-1]),last_predicted_ah=float(pred[-1]))
        curves.append(dict(id=c['id']+' / '+c['protocol'],split=c['split'],days=[r['days'] for r in c['references']],
            measured_capacity_ah=y.tolist(),predicted_capacity_ah=pred.tolist(),rmse_fraction=rmse))
    profile=dict(model_id='panasonic-ncr18650b',component='calendar_protocol_capacity',qualification='candidate',native_installed=False,
        nominal_capacity_ah=3.25,parameters=p.tolist(),with_checkup_charge=with_charge,
        equation='C/C0=exp[-exp(p0+p1*1000*(1/298.15-1/T_K)+p2*S+p3*S^2)*(days/365)^p4 - epsilon*Qpositive/3.25Ah]; S=SOC_fraction-0.5',
        epsilon=float(np.exp(p[5])) if with_charge else 0.,
        apparent_activation_energy_j_mol=float(p[1]*1000*8.314462618),
        temperature_c_range=[0,45],soc_fraction_range=[.15,.95],maximum_days=max(c['references'][-1]['days'] for c in train),
        training_cells=[c['id'] for c in train],development_cells=[c['id'] for c in calendar if c['split']!='fit'],
        source_series=str(series),source_manifest_sha256=digest(series/'manifest.json'),final_validation_opened=False,
        license='CC-BY-4.0',source_url='https://doi.org/10.5281/zenodo.7896429',
        attribution='Galijatovic et al., Ageing Data of Lithium-ion Panasonic NCR18650B Battery Cells, 2023',
        limits=['Elapsed age and charge exposure are strongly correlated; no unique calendar/checkup decomposition claimed',
                'Repeated reference tests at other temperatures are part of the observed protocol; nominal storage T is not a resolved temperature history',
                'Capacity is the second ~1C discharge to 2.5 V in RTP25; it is not equilibrium cyclable lithium',
                'One fit cell per condition; do not extrapolate as universal material kinetics',
                'Cycling L03 cases are not fitted by this calendar law; gas/thermal/native coupling not installed'])
    save(output/'frozen-candidate.json',profile)
    save(output/'report.json',dict(cases=reports,selection=history))
    save(output/'status.json',dict(kind='calendar_capacity',model=profile['model_id'],run=output.name,status='calendar first pass complete',
        stage='Six nominal storage conditions with repeated characterization',holdout='37 whole final cells remain sealed',
        assessment='Development cell excluded from fitting; clock/charge separation remains conditional',cases=curves))
    print(json.dumps(dict(with_charge=with_charge,parameters=p.tolist(),cases=reports),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('series',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();run(args.series,args.output)
