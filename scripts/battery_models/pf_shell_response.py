"""PF casing response from complete drive inputs and explicit chamber cooldowns.

No HPPC gap filling. Whole final tests stay sealed. Previously exposed warm
US06/HWFTa select thermal parameters; other drives and pauses check transfer.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares, minimize_scalar
from .characterization import load
from .electrical_campaign import row
from .shell_response import prepare, simulate, curve
from .sources import save, digest
from .splits import Policy
from .ncr_fresh_response import GEOMETRY as NOMINAL_18650

GEOMETRY=dict(NOMINAL_18650,evidence='Nominal PF18650 envelope; finite 0.2mm steel casing is an explicit prior, not fitted NCR/FSRI properties')


def run(prior, audit, output):
    output.mkdir(parents=True,exist_ok=False)
    profile=json.loads(prior.read_text())['parameters'];root=Path(profile['source'])
    policy=Policy(Path(profile['split_policy']['path']),root,profile['model_id'])
    inventory=json.loads(audit.read_text());groups=profile['temperature_groups']
    selected=[];rejected=[]
    for item in inventory:
        path=Path(item['path']);reason=None
        group=next((g for g in groups if g in path.parts),None)
        if group is None:reason='No retained temperature group'
        elif item.get('rows',0)<20:reason='Insufficient samples'
        elif item.get('charge_error_ah',1)>.01:reason='Incomplete logged input/counter disagreement'
        elif not ('Pause' in path.name or 'Drive' in str(path.parent)):reason='Not complete rested drive or chamber pause; charge/HPPC boundary requires separate history'
        elif abs(item.get('initial_i',1))>.15 or abs(item.get('initial_ah',1))>.002 or item.get('initial_v',0)<4.1:reason='No declared rested full-charge start'
        if reason:rejected.append(dict(path=str(path),reason=reason));continue
        selected.append(dict(item,group=group))
    # One disclosed training pause supplies an equilibrium bath estimate only
    # if its long endpoint is consistent with the source chamber setting.
    baths={};pause_fit={}
    for group in groups:
        nominal=float(group.replace('degC',''))
        candidates=[r for r in selected if r['group']==group and 'Pause' in r['path'] and r['duration_s']>=3000]
        for item in sorted(candidates,key=lambda r:r['path']):
            path=Path(item['path']);policy.allow_calibration_read(path);a=load(path)
            tail=a['temperature_c'][a['time']>=a['time'][-1]-300]
            if abs(float(np.mean(tail))-nominal)<=2 and np.ptp(tail)<.5:
                baths[group]=float(np.mean(tail)+273.15);pause_fit[group]=item['path'];break
    save(output/'plan.json',dict(model_id=profile['model_id'],prior=str(prior),prior_sha256=digest(prior),
        audit=str(audit),audit_sha256=digest(audit),geometry=GEOMETRY,
        training='Previously exposed 25C US06 and HWFTa; first stable long pause per setting selects chamber h',
        final_opened=False,baths_k=baths,training_pause=pause_fit,
        limits=['Bath inferred from declared training pause equilibrium, not each check trajectory',
                'Initial core equals observed initial shell; charge prehistory gradient unknown',
                'Positive fixed nominal-temperature electrical coefficients, not a continuous R(T) model',
                'Steel thickness/cp are priors; no unique material identification; no native promotion']))
    for name in ('pf_shell_response.py','shell_response.py','cell_thermal.py','polarization.py'):
        (output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    def get(item):
        path=Path(item['path']);policy.allow_calibration_read(path);a=load(path);a['time']-=a['time'][0]
        a['current_interpolation']='right_hold';a['ah']=np.r_[0.,np.cumsum(np.diff(a['time'])*a['current'][1:])/3600]
        r=row(path.name,a);r.update(geometry=GEOMETRY,radial_layers=24,ambient_k=baths[item['group']])
        g=dict(groups[item['group']]);g['rc_branches']=[dict(resistance_ohm=g['r1_ohm'],tau_s=g['tau_s'])]
        prepare([r],g);return r
    training=[get(r) for r in selected if r['group']=='25degC' and any(x in r['path'] for x in ('_US06_','_HWFTa_'))]
    if len(training)!=2:raise ValueError('Expected two declared warm training drives')
    status=dict(kind='thermal',model=profile['model_id'],run=output.name,status='running',cases=[],stage='PF finite shell fit',
        thermal_plot_title='PF casing and contents',sensor_label='Calculated steel shell',bath_label='Training pause equilibrium',
        thermal_description='Cylinder plus finite steel; original current; whole final protocols sealed')
    calls=0
    def residual(p):
        nonlocal calls
        calls+=1;parts=[];curves=[]
        for r in training:
            out,_=simulate(p,r);mask=r['selected']&~r['check']
            parts.append((out['shell_k'][mask]-273.15-r['trace']['temperature_c'][mask])/np.sqrt(mask.sum()))
            if calls%10==1:curves.append(curve(r,out))
        if curves:status.update(cases=curves,evaluations=calls);save(output/'status.json',status)
        return np.r_[np.concatenate(parts),.1*np.diff(p[3:]),.02*p[3:]]
    fit=least_squares(residual,np.r_[np.log([2e6,1.,20.]),np.zeros(5)],
        bounds=(np.r_[np.log([.8e6,.05,1.]),np.full(5,-.5)],np.r_[np.log([4e6,30.,200.]),np.full(5,.5)]),
        max_nfev=100,diff_step=1e-4,x_scale='jac')
    if not fit.success:raise ValueError('PF thermal optimizer did not converge')
    p=fit.x;fixtures={'25degC':float(p[2])};training_ids={r['id'] for r in training};del training
    for group,path in pause_fit.items():
        if group=='25degC':continue
        item=next(r for r in selected if r['path']==path);r=get(item)
        def cost(logh):
            trial=p.copy();trial[2]=logh;out,_=simulate(trial,r)
            return float(np.mean((out['shell_k']-273.15-r['trace']['temperature_c'])**2))
        opt=minimize_scalar(cost,bounds=np.log([1.,200.]),method='bounded',options=dict(xatol=.005))
        if opt.success:fixtures[group]=float(opt.x)
    save(output/'frozen-candidate.json',dict(model_id=profile['model_id'],geometry=GEOMETRY,parameters=p.tolist(),
        fixture_log_h=fixtures,baths_k=baths,qualification='candidate',native_installed=False,source_plan=str(output/'plan.json')))
    reports=[];status['cases']=[]
    for item in selected:
        if item['group'] not in fixtures:
            rejected.append(dict(path=item['path'],reason='No qualified training bath'));continue
        r=get(item);trial=p.copy();trial[2]=fixtures[item['group']];out,_=simulate(trial,r);fine,_=simulate(trial,r,layers=48)
        e=out['shell_k']-273.15-r['trace']['temperature_c'];role='fit' if r['id'] in training_ids or item['path']==pause_fit[item['group']] else 'development_check'
        reports.append(dict(id=r['id'],group=item['group'],split=role,shell_rmse_k=float(np.sqrt(np.mean(e*e))),shell_max_abs_k=float(max(abs(e))),
            radial_doubling_max_k=float(max(abs(out['shell_k']-fine['shell_k']))),thermal_max_residual_j=float(max(abs(out['residual_j']))),
            core_max_c=float(max(out['core_k'])-273.15)))
        status['cases'].append(curve(r,out));save(output/'status.json',status);save(output/'report.json',reports)
        print(item['group'],r['id'],reports[-1]['shell_rmse_k'],flush=True)
    status.update(status='all admissible unsealed PF drives/pauses assessed');save(output/'status.json',status);save(output/'input-rejections.json',rejected)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('prior','audit','output'):p.add_argument(name,type=Path)
    a=p.parse_args();run(a.prior,a.audit,a.output)
