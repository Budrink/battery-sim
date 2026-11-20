"""Conditional, finite-retention response candidates for HG2 identification.

These are comparison models, NOT native R1 laws or estimates of precursor yield.
No cell ID enters a predictor. Integrated hazards remain nonnegative. Stress
features refer to programmed bath/current/voltage, not a reconstructed T(t).
"""
import numpy as np
from scipy.special import expit, logit
from .model import EPSILON_MAX

FEATURES = ('intercept', 'bath_25_to_40C', 'log_charge_C', 'temperature_charge',
            'upper_voltage', 'lower_voltage', 'log_discharge_C', 'temperature_upper')
FAMILIES = ('constant', 'stress', 'passivation_knee', 'sharper_knee')


def features(cfg):
    t = (float(cfg['age_temp'])-25)/15
    calendar = cfg['age_type']=='1'
    charge = float(cfg['I_chg_max_cyc_A'])/3 if not calendar else 1/3
    discharge = abs(float(cfg['I_dischg_max_cyc_A']))/3 if not calendar else 1/3
    upper = (float(cfg['V_max_cyc_V'])-4.092)/.108 if not calendar else 1
    lower = (3.249-float(cfg['V_min_cyc_V']))/.749 if not calendar else 1
    c = np.log(charge*3)
    if calendar: t=0  # checkups charge at RT, not the storage bath temperature
    return np.array([1,t,c,t*c,upper,lower,np.log(discharge*3),t*upper])


def parameters(family, previous):
    """Carry the prior common epsilon/calendar seed into every model family."""
    eps=previous['charge_degradation_per_nominal_charge']
    calendar=np.array(list(previous['calendar_hazard_per_day'].values()))
    if family=='constant':
        return np.r_[eps,calendar], np.zeros(5), np.r_[EPSILON_MAX,np.full(4,.005)]
    a=np.zeros(8);a[0]=logit(eps/(EPSILON_MAX*.99))
    if family=='stress':
        return np.r_[a,calendar], np.r_[np.full(8,-12.),np.zeros(4)], np.r_[np.full(8,12.),np.full(4,.005)]
    if family=='sharper_knee':
        x,lo,hi=parameters('passivation_knee',previous)
        return np.r_[x,0.,0.,0.,1.],np.r_[lo,-12.,-12.,-12.,0.],np.r_[hi,12.,12.,12.,6.]
    # Independent slowing and accelerating contributions to cumulative hazard.
    b=np.zeros(8);b[0]=-5
    return (np.r_[a,calendar,b,np.full(4,1e-5),np.log(100),np.log(100)],
            np.r_[np.full(8,-12.),np.zeros(4),np.full(8,-12.),np.zeros(4),np.log(5),np.log(5)],
            np.r_[np.full(8,12.),np.full(4,.005),np.full(8,12.),np.full(4,.005),np.log(2000),np.log(2000)])


def retention(p, family, case, pulses=False):
    if pulses and case.get('interval_exposure'):
        # Pulse locations between checkups use the same explicit interpolation
        # approximation as the original aggregate-throughput identification.
        return np.interp(case['pulse_time'],case['time'],retention(p,family,case))
    t=case['pulse_days' if pulses else 'days']
    q=case['pulse_nominal_charges' if pulses else 'nominal_charges']
    g=case['group']
    if family=='constant': return np.exp(-p[0]*q-p[1+g]*t)
    f=case.get('stress_features')
    if f is None: f=features(case['configuration'])
    interval=case.get('interval_exposure',False)
    def coefficient(features,offset):
        value=features@p[offset:offset+8]
        if family=='sharper_knee' and offset==12:
            extra=np.stack([features[...,1]*features[...,5],features[...,2]*features[...,5],
                            features[...,2]*features[...,4]],axis=-1)
            value+=extra@p[26:29]
        return expit(value)
    def weighted_coefficient(offset):
        value=coefficient(f,offset)
        if interval:
            weight=case['operation_fraction']
            value=weight*value+(1-weight)*coefficient(case['checkup_features'],offset)
        return value
    a=EPSILON_MAX*.99*weighted_coefficient(0)
    if family=='stress':
        electrical=np.cumsum(a*np.diff(q,prepend=0.)) if interval else a*q
        return np.exp(-electrical-p[8+g]*t)
    tau_q,tau_t=np.exp(p[24:26])
    # Each charge's first-step electrical loss stays <0.1% (also for extremes).
    power=p[29] if family=='sharper_knee' else 0.
    b=EPSILON_MAX*.009*weighted_coefficient(12)
    slow=tau_q*np.log1p(q/tau_q);fast=q*q*(1+q/100)**power
    hazard=np.cumsum(a*np.diff(slow,prepend=0.)+b*np.diff(fast,prepend=0.)) if interval else a*slow+b*fast
    hazard+=p[8+g]*tau_t*np.log1p(t/tau_t)+p[20+g]*t*t/1000
    return np.exp(-hazard)


def residual(p, family, cases, prefix=False, penalty=True):
    out=[]
    for c in cases:
        if c['split']!='fit': continue
        end=max(3,int(np.ceil(len(c['days'])*.7))) if prefix else len(c['days'])
        out.extend((retention(p,family,c)[1:end]-c['capacity'][1:end]/c['initial_capacity'])/np.sqrt(end-1))
    # Weak regularization on stress slopes; no per-cell coefficients.
    if penalty and family!='constant':
        out.extend(.002*p[1:8])
        if family in ('passivation_knee','sharper_knee'): out.extend(.002*p[13:20])
        if family=='sharper_knee': out.extend(.002*p[26:29])
    return np.asarray(out)


def capacity_scores(p, family, cases, tail=False):
    errors=[]
    for c in cases:
        start=max(3,int(np.ceil(len(c['days'])*.7))) if tail else 1
        if start>=len(c['days']): continue
        e=retention(p,family,c)[start:]-c['capacity'][start:]/c['initial_capacity']
        errors.append(float(np.sqrt(np.mean(e*e))))
    return dict(cells=len(errors),capacity_rmse_fraction=float(np.sqrt(np.mean(np.square(errors)))),
                maximum_cell_capacity_rmse_fraction=max(errors))
