"""Kokam SLPB533459H4: fixed-protocol aging and fresh pseudo-OCV.

Whole physical cells are held out before reading observations. Exposure is the
documented Artemis drive-cycle count, NOT inferred positive Ah or native R1.
Oxford-derived parameter/data artifacts retain ODbL attribution.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.optimize import least_squares
from .aging import cycle_hazard
from .sources import digest,save


def calibration_cells(policy):
    """Validate the whole-cell partition before any source observations are read."""
    if policy.get('model_id') != 'kokam-slpb533459h4':
        raise ValueError('Split belongs to a different model')
    roles = ('fit', 'development_check', 'final_validation')
    groups = [policy.get(role, []) for role in roles]
    if any(not group for group in groups):
        raise ValueError('Every split must contain whole cells')
    names = [name for group in groups for name in group]
    if len(names) != len(set(names)):
        raise ValueError('Cell partitions overlap')
    if set(names) != {f'Cell{i}' for i in range(1, 9)}:
        raise ValueError('Split must account for all eight Oxford cells')
    return groups[0], groups[1]


def response(p,n,family):
    epsilon,tau,knee=np.exp(p[:3]);power=p[3]
    return np.exp(-cycle_hazard(n,epsilon,tau,knee,power,family))


def extract(source,names):
    cases=[]
    for name in names:
        # scipy skips all other named variables; final cells are never decoded.
        raw=loadmat(source,variable_names=[name],simplify_cells=True)[name]
        cycle=[];capacity=[];duration=[];ocvs=[]
        for label,row in sorted(raw.items()):
            if 'C1dc' not in row:continue
            trace=row['C1dc'];q=np.asarray(trace['q'],dtype=float)
            if len(q)<2 or not np.isfinite(q).all():raise ValueError('Invalid capacity '+name+'/'+label)
            cycle.append(int(label[3:]));capacity.append(abs(float(q[-1]-q[0]))/1000)
            duration.append(float(trace['t'][-1]-trace['t'][0]))
            if label=='cyc0000':
                ocv=row['OCVdc'];q0=np.asarray(ocv['q']);soc=1-abs(q0-q0[0])/abs(q0[-1]-q0[0])
                ocvs=np.interp(np.linspace(0,1,21),soc[::-1],np.asarray(ocv['v'])[::-1]).tolist()
        if not cycle or cycle[0]!=0:raise ValueError('Initial characterization absent: '+name)
        q=np.asarray(capacity);duration=np.asarray(duration)
        # Readme labels t seconds, but actual C1 traces use MATLAB day numbers.
        # Preserve original source and verify the interpretation with known 740mA.
        implied_current=q*3600/(duration*86400)
        if np.max(abs(implied_current/.740-1))>.02:
            raise ValueError('Unresolved time/current units: '+name)
        cases.append(dict(id=name,n=np.asarray(cycle),capacity=q,ocv_v=ocvs,
                          duration_raw=duration.tolist(),time_scale_to_seconds=86400.,
                          max_current_consistency_fraction=float(np.max(abs(implied_current/.740-1)))))
    return cases


def fit(cases,family,mask_rule):
    n=[];y=[];w=[]
    for c in cases:
        mask=mask_rule(np.arange(len(c['n']))) & (c['n']>0)
        n.extend(c['n'][mask]);y.extend(c['capacity'][mask]/c['capacity'][0]);w.extend(np.full(mask.sum(),1/np.sqrt(mask.sum())))
    n,y,w=map(np.asarray,(n,y,w));best=None
    for knee in (10000.,30000.):
        initial=np.r_[np.log([.0001,1000.,knee]),2.]
        result=least_squares(lambda p:(response(p,n,family)-y)*w,initial,
            bounds=(np.r_[np.log([1e-8,1.,100.]),1.],np.r_[np.log([.001,10000.,1e5]),8.]),max_nfev=2000)
        if result.success and (best is None or result.cost<best.cost):best=result
    if best is None:raise ValueError('Aging fit failed')
    return best.x


def run(source,policy_path,output):
    policy=json.loads(policy_path.read_text())
    fit_names, development_names = calibration_cells(policy)
    output.mkdir(parents=True,exist_ok=False)
    cases=extract(source,fit_names);history=[];choice=None
    for family in ('log_power','saturation_power'):
        p=fit(cases,family,lambda k:k%3!=2)
        errors=[]
        for c in cases:
            mask=np.arange(len(c['n']))%3==2
            errors.append(np.mean((response(p,c['n'][mask],family)-c['capacity'][mask]/c['capacity'][0])**2))
        score=float(np.sqrt(np.mean(errors)));history.append(dict(family=family,missing_fit_points_rmse=score))
        if choice is None or score<choice[0]:choice=score,family
    family=choice[1];p=fit(cases,family,lambda k:np.ones(len(k),dtype=bool))
    # Only after fitting; final cells remain sealed, not loaded even for a plot.
    cases+=extract(source,development_names)
    reports={};curves=[]
    for c in cases:
        predicted=response(p,c['n'],family)*c['capacity'][0]
        split='fit' if c['id'] in policy['fit'] else 'development_other_cell'
        reports[c['id']]=dict(split=split,rmse_fraction=float(np.sqrt(np.mean(((predicted-c['capacity'])/c['capacity'][0])**2))),
                              checks=len(c['n']),max_current_consistency_fraction=c['max_current_consistency_fraction'])
        curves.append(dict(id=c['id'],split=split,cycle_count=c['n'].tolist(),
            measured_capacity_ah=c['capacity'].tolist(),predicted_capacity_ah=predicted.tolist(),
            rmse_fraction=reports[c['id']]['rmse_fraction']))
    profile=dict(model_id='kokam-slpb533459h4',nominal_capacity_ah=.740,geometry='pouch',
        qualification='candidate',native_installed=False,source=str(source),source_sha256=digest(source),
        split_policy=str(policy_path),split_policy_sha256=digest(policy_path),final_validation_opened=False,
        family=family,epsilon=float(np.exp(p[0])),tau_drive_cycles=float(np.exp(p[1])),
        knee_drive_cycles=float(np.exp(p[2])),power=float(p[3]),
        equation='C/C0=exp[-epsilon*tau*f(n/tau)-(n/knee)^power]; n=Artemis drive-cycle count',
        exposure='Actual protocol cycle count, not full equivalent cycles or positive-charge throughput',
        temperature_c=40.,ocv_soc=np.linspace(0,1,21).tolist(),
        fresh_pseudo_ocv_v=np.mean([c['ocv_v'] for c in cases if c['id'] in policy['fit']],axis=0).tolist(),
        time_units='Raw t is consistent with MATLAB day timestamps; 86400 factor checked against C1 current/charge. Readme labels seconds.',
        license='ODbL-1.0; individual contents DbCL-1.0',
        attribution='Oxford Battery Degradation Dataset 1, Howey and Birkl, 2017; doi:10.5287/bodleian:KO2kdmYGg; Birkl, Diagnosis and Prognosis of Degradation in Lithium-Ion Batteries, DPhil thesis, Oxford 2017',
        limits=['One fixed 40 C protocol; no temperature/current generalization identified',
                'No material thermal coefficients or microscopic R1 stock inferred',
                'Pseudo-OCV has finite 40mA load; it is not an exact equilibrium potential'])
    save(output/'frozen-candidate.json',profile);save(output/'report.json',dict(cases=reports,selection=history))
    save(output/'status.json',dict(kind='cycle_aging',model=profile['model_id'],run=output.name,status='first-pass aging complete',
        stage='Kokam fixed Artemis protocol at 40 C',holdout='Cell4 and Cell8 sealed; no validation observations read',
        assessment='Four fit cells, two development cells; true cycle count, no invented charge throughput',cases=curves))
    (output/'source.py').write_text(Path(__file__).read_text())
    print(json.dumps(reports,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('policy',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();run(a.source,a.policy,a.output)
