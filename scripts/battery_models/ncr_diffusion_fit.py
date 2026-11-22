"""Calibrate a charge-conserving surface/bulk electrical observation.

Fresh first repeats on117/079 fit the common potential; their second repeats
check it. Aged first repeats identify effective Q/tau/R, then predict the
second repeat. This is conditional characterization, NOT a lifetime forecast.
Other physical cells are opened only after common parameters are frozen.
"""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.optimize import least_squares
from scipy.optimize import brentq
from scipy.special import expit,logit

from .charge_diffusion import potential, initial_occupancy, driven_trajectory, cutoff, EPS
from .ncr_diffusion_data import load
from .sources import save, digest


def predict(row, ocv, q, f, tau, r0, rf):
    # Numerical extension only inside optimizer residuals. Accepted solutions
    # must have zero physical-domain violations; no clipped state is promoted.
    vlo, vhi = float(potential(0., ocv)), float(potential(1., ocv))
    initial = np.clip(row['initial_v'], vlo, vhi)
    z0 = initial_occupancy(initial, ocv)
    full = driven_trajectory(row['full_time'], row['full_current'], z0, q, f, tau, r0, rf)
    state={k:v[row['selected']] for k,v in full.items()}
    s = state['surface']; b = state['bulk']
    clipped = np.clip(s, 0., 1.)
    slope = ocv[1]+ocv[2]/(clipped+EPS)+ocv[3]/(1-clipped+EPS)
    volts = potential(clipped, ocv)+(s-clipped)*slope+r0*state['current']+state['fast_voltage']
    violation = np.r_[np.minimum(s, 0.), np.maximum(s-1, 0.), np.minimum(b, 0.), np.maximum(b-1, 0.), initial-row['initial_v']]
    return volts, state, z0, violation


def residual(row, prediction, violation):
    parts = [(prediction[m]-row['voltage'][m])/np.sqrt(m.sum()) for m in (row['loaded'], row['rest'])]
    return np.concatenate(parts+[1000*violation/np.sqrt(len(violation))])


def tau_limit(rows,ocv,q,f):
    """Feasible optimizer coordinates; actual model states are never clipped."""
    limits=[]
    for row in rows:
        z=initial_occupancy(np.clip(row['initial_v'],potential(0.,ocv),potential(1.,ocv)),ocv)
        def minimum(tau):
            s=driven_trajectory(row['full_time'],row['full_current'],z,q,f,tau,0.,0.)
            return float(np.min(s['surface']))
        if minimum(.0001)<=0:return .0001
        if minimum(1e6)>0:limits.append(1e6)
        else:limits.append(brentq(minimum,.0001,1e6,xtol=1e-8))
    return min(limits)


def score(row, ocv, q, f, tau, r0, rf):
    v, state, z0, invalid = predict(row, ocv, q, f, tau, r0, rf)
    valid = bool(np.max(abs(invalid)) < 1e-10)
    event = cutoff(row['current_a'], z0, q, f, tau, r0, rf, ocv)
    error = v-row['voltage']
    return dict(cell=row['cell'], day=row['day'], test=row['test'], repeat=row['repeat'],
        measured_capacity_ah=row['capacity_ah'], q_ah=float(q), tau_s=float(tau), r0_ohm=float(r0),
        surface_fraction=float(f), fast_r_ohm=float(rf), initial_soc=float(z0),
        loaded_rmse_v=float(np.sqrt(np.mean(error[row['loaded']]**2))),
        rest_rmse_v=float(np.sqrt(np.mean(error[row['rest']]**2))),
        max_error_v=float(np.max(abs(error))), valid_domain=valid,
        max_domain_violation=float(np.max(abs(invalid))), cutoff=event,
        predicted_capacity_ah=event['capacity_ah'] if event and event['event']=='voltage_cutoff' else None,
        partition_residual=float(np.max(abs(f*state['surface']+(1-f)*state['bulk']-state['mean']))),
        cc_charge_error_ah=row['cc_charge_error_ah'], source_sha256=row['source_sha256'])


def gui_case(row, v):
    # Reuse the established electrical monitor schema.
    e = v-row['voltage']
    return dict(id=f"{row['cell']}/day{row['day']:.1f}/repeat{row['repeat']+1}",
        split='conditional_first_repeat_fit' if row['repeat']==0 else 'withheld_repeat_check',
        time_s=row['time'].tolist(), measured_voltage_v=row['voltage'].tolist(),
        predicted_voltage_v=v.tolist(), voltage_rmse_v=float(np.sqrt(np.mean(e*e))))


def run(output, fraction, seed_run=None):
    output.mkdir(parents=True, exist_ok=False)
    profile = Path('examples/battery-models/panasonic-ncr18650b-fresh-electrical-v1.json')
    seed = json.loads(profile.read_text())['parameters']
    prior = least_squares(lambda p: potential(np.asarray(seed['soc']), p)-seed['ocv_v'],
        [3.3, .8, .02, .005], bounds=([2.8, .05, .001, .001], [3.8, 1.5, .2, .2])).x
    save(output/'plan.json', dict(law='Two charge reservoirs + monotone Nernst-like OCV + inherited fast3s RC',
        ocv='a+b*z+c*log(z+eps)-d*log(1-z+eps); b,c,d>0',eps=EPS,
        source_reference='https://docs.pybamm.org/en/v25.12.1/source/examples/notebooks/models/SPM.html',
        interpretation='Effective reduced diffusion approximation, not an identified SPM electrode model',
        fit_cells=['2_117','2_079'], development_cells=['2_118','2_081'], final_opened=False,
        frozen_fraction=fraction, seed_profile=str(profile), seed_sha256=digest(profile),seed_run=str(seed_run),
        capacity_bound_ah=3.25, initial_ocv_parameters=prior.tolist(),
        native_installed=False, independent_lifetime_validation=False,
        boundary='Measured pre-discharge rest voltage initializes equilibrium occupancy; no subsequent resets',
        roles='Common law fit fresh first repeats. Each aged first repeat fits effective Q/tau/R; second repeat predicts cutoff without its capacity/voltage targets.',
        temperature='Nominal RTP25 effective electrical law; measured self-heating not yet coupled'))
    for name in ('ncr_diffusion_fit.py','ncr_diffusion_data.py','charge_diffusion.py'):
        shutil.copyfile(Path(__file__).with_name(name), output/name)
    status = dict(kind='electrical', model='panasonic-ncr18650b', run=output.name, status='running',
        stage='Fresh Nernst-like potential and charge diffusion', holdout='Second repeats held out; final cells sealed', cases=[])
    save(output/'status.json', status)
    live = Path('data/calibration/model-electrical-live/status.json'); tmp = live.with_suffix('.new')
    tmp.unlink(missing_ok=True); tmp.symlink_to((output/'status.json').resolve()); tmp.replace(live)
    train = [r for c in ('2_117','2_079') for r in load(c, True) if r['repeat']==0]
    lower = [2.8,.05,.001,.001,2.8,np.log(.1),np.log(.005),np.log(.0001)]
    upper = [3.8,1.5,.2,.2,3.25,np.log(2000.),np.log(.3),np.log(.2)]
    calls = 0
    def physical(x):
        p=np.array(x,copy=True)
        p[5]=np.log(tau_limit(train,p[:4],p[4],fraction)*expit(x[5]))
        return p
    def fresh(p):
        nonlocal calls
        p=physical(p)
        ocv = p[:4]; q = p[4]; tau,r0,rf = np.exp(p[5:])
        out = []
        for r in train:
            v,_,_,bad = predict(r,ocv,q,fraction,tau,r0,rf); out.extend(residual(r,v,bad))
        calls += 1
        if calls%100==0:
            status['stage']=f'Fresh circuit fit: calls{calls}, residual{np.linalg.norm(out):.5g}'
            status['cases']=[gui_case(r,predict(r,ocv,q,fraction,tau,r0,rf)[0]) for r in train]
            save(output/'status.json',status); print(status['stage'],flush=True)
        return out
    attempts = []
    starts = [[*prior,3.24,np.log(t),np.log(np.mean(seed['r0_ohm'])),np.log(seed['rc_branches'][0]['resistance_ohm'])] for t in (30.,100.)]
    if seed_run:
        starts=[r['parameters'] for r in json.loads((seed_run/'fresh-attempts.json').read_text())]
    lower[5]=-16.;upper[5]=16.
    for start in starts:
        start=np.array(start)
        cap=tau_limit(train,start[:4],start[4],fraction)
        start[5]=logit(np.clip(np.exp(start[5])/cap,.001,.999))
        opt = least_squares(fresh,start,bounds=(lower,upper),max_nfev=1000,x_scale='jac',ftol=1e-5,xtol=1e-8,gtol=1e-8)
        attempts.append(dict(parameters=physical(opt.x).tolist(),cost=float(opt.cost),success=bool(opt.success),nfev=opt.nfev))
        save(output/'fresh-attempts.json',attempts)
    converged=[r for r in attempts if r['success']]
    if not converged: raise ValueError('No converged fresh fit; failed attempts preserved')
    best=min(converged,key=lambda r:r['cost'])
    p=np.array(best['parameters']); ocv=p[:4]; q=p[4]; tau,r0,rf=np.exp(p[5:])
    frozen=dict(ocv_parameters=ocv.tolist(),capacity_ah=float(q),surface_fraction=fraction,
        tau_s=float(tau),r0_ohm=float(r0),fast_r_ohm=float(rf),fast_tau_s=3.,fit=best,eps=EPS)
    save(output/'frozen-common.json',frozen)
    reports=[]; histories={}; plots=[]
    for cell in ('2_117','2_079','2_118','2_081'):
        rows=load(cell); first=[r for r in rows if r['repeat']==0]
        start=np.r_[q,np.log(tau),np.log(r0)]
        for number,row in enumerate(first):
            z0=initial_occupancy(row['initial_v'],ocv)
            time=row['full_time'];current=row['full_current']
            qmin=-float(np.min(np.r_[0.,np.cumsum(np.diff(time)*(current[:-1]+current[1:]))/7200]))/z0
            if qmin>=3.25:raise ValueError('Observed charge exceeds permitted initial stock')
            def unpack(x):
                qq=qmin+(3.25-qmin)*expit(x[0]);tt=tau_limit([row],ocv,qq,fraction)*expit(x[1])
                return qq,tt,np.exp(x[2])
            def local(x):
                qq,tt,rr=unpack(x)
                vv,_,_,bad=predict(row,ocv,qq,fraction,tt,rr,rf)
                return residual(row,vv,bad)
            qq=np.clip(start[0],qmin+(3.25-qmin)*.001,3.25-(3.25-qmin)*.001)
            encoded=[logit((qq-qmin)/(3.25-qmin)),logit(np.clip(np.exp(start[1])/tau_limit([row],ocv,qq,fraction),.001,.999)),start[2]]
            opt=least_squares(local,encoded,bounds=([-16.,-16.,np.log(.005)], [16.,16.,np.log(.5)]),
                max_nfev=250,x_scale='jac',ftol=1e-9,xtol=1e-9,gtol=1e-9)
            if not opt.success: raise ValueError(f'Conditional fit failed {cell} {number}')
            qq,tt,rr=unpack(opt.x);start=np.array([qq,np.log(tt),np.log(rr)])
            pair=[r for r in rows if r['test']==row['test']]
            pair_curves=[]
            for r in pair:
                result=score(r,ocv,qq,fraction,tt,rr,rf); reports.append(result)
                vv=predict(r,ocv,qq,fraction,tt,rr,rf)[0]; pair_curves.append(gui_case(r,vv))
                if number in (0,len(first)-1): plots.append((r,vv,result))
            histories.setdefault(cell,[]).append(dict(day=row['day'],parameters=start.tolist(),cost=float(opt.cost)))
            status.update(stage=f'{cell} checkup{number+1}/{len(first)}: fit first repeat, predict second',cases=pair_curves)
            save(output/'status.json',status); save(output/'report.json',reports); save(output/'conditional-parameters.json',histories)
            print('pair',cell,number,round(qq,4),round(tt,2),round(reports[-1]['loaded_rmse_v'],4),reports[-1]['predicted_capacity_ah'],flush=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(4,2,figsize=(13,14))
    chosen=[x for x in plots if x[0]['repeat']==1]
    for ax,(r,vv,sc) in zip(axes.flat,chosen):
        ax.plot(r['time'],r['voltage'],label='Measured second repeat');ax.plot(r['time'],vv,label='Predicted from first')
        ax.set(title=f"{r['cell']} day{r['day']:.1f}, RMSE {sc['loaded_rmse_v']:.3f}V",xlabel='Time from discharge onset, s',ylabel='Voltage, V');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(output/'comparison.png',dpi=130);plt.close(fig)
    status.update(status='complete; conditional electrical characterization',stage='No lifetime forecast or native promotion')
    save(output/'status.json',status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--fraction',type=float,default=.3)
    p.add_argument('--seed-run',type=Path)
    a=p.parse_args()
    try: run(a.output,a.fraction,a.seed_run)
    except Exception as error:
        status_path=a.output/'status.json'
        if status_path.exists():
            s=json.loads(status_path.read_text());s.update(status='failed; prefix preserved',stage=str(error));save(status_path,s)
        raise
