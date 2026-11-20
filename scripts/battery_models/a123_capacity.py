"""First-pass A123 WLTP capacity law from two fit cells; final cell stays sealed.

Stress uses published input current RMS and throughput, never target lifetime.
Nominal WLTP-only throughput is not the measured full-life charge ledger. The
law includes auxiliary characterization implicitly and is not native chemistry.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .sources import digest, save


def response(parameters,throughput_ah,current_rms_a):
    q=np.asarray(throughput_ah)
    if np.any(q<0) or not np.isfinite(q).all() or not np.isfinite(current_rms_a) or current_rms_a<=0:
        raise ValueError('Nonnegative finite exposure and positive current required')
    log_a,b,power=parameters
    return np.exp(-np.exp(log_a)*(current_rms_a/7.)**b*(q/1000.)**power)


def run(observations_path,output,seed_path):
    data=json.loads(observations_path.read_text())
    if data['model_id']!='a123-anr26650m1-b' or data['final_validation_opened']:
        raise ValueError('Unopened model-specific training observations required')
    policy_path=Path(data['policy']);identity_path=Path(data['identity_evidence'])
    if digest(policy_path)!=data['policy_sha256'] or digest(identity_path)!=data['identity_sha256']:
        raise ValueError('Split or identity changed')
    policy=json.loads(policy_path.read_text());identity=json.loads(identity_path.read_text())
    cases=data['cases']
    if {c['id'] for c in cases}!=set(policy['fit']) or any(c['split']!='fit' for c in cases):
        raise ValueError('Only original fit histories allowed')
    inputs=identity['nominal_protocol_inputs']
    for c in cases:
        c['q']=np.array(c['wltp_repetitions'])*inputs['positive_charge_per_wltp_ah'][c['id']]
        c['current']=inputs['current_rms_a'][c['id']]
        c['retention']=np.array(c['capacity_ah'])/c['capacity_ah'][0]
    output.mkdir(parents=True,exist_ok=False)
    (output/'source.py').write_text(Path(__file__).read_text())
    def residual(p):
        return np.concatenate([(response(p,c['q'],c['current'])-c['retention'])/np.sqrt(len(c['q'])) for c in cases])
    seed=json.loads(seed_path.read_text())
    seed=seed.get('parameters',seed)
    if seed['model_id']!=data['model_id']:raise ValueError('Incompatible cell model seed')
    fit=least_squares(residual,[np.log(seed['a']),seed['b'],seed['power']],bounds=([-20.,0.,.1],[5.,15.,6.]),jac='cs',max_nfev=2000)
    if not fit.success:raise ValueError('Capacity fit failed')
    reports,curves={},[]
    for c in cases:
        predicted=response(fit.x,c['q'],c['current'])*c['capacity_ah'][0]
        error=(predicted-np.array(c['capacity_ah']))/c['capacity_ah'][0]
        reports[c['id']]=dict(rmse_fraction=float(np.sqrt(np.mean(error**2))),
            max_abs_fraction=float(np.max(abs(error))),references=len(error),split='fit',
            final_capacity_ah=c['capacity_ah'][-1],final_predicted_capacity_ah=float(predicted[-1]))
        curves.append(dict(id=c['id'],split='fit',cycle_count=c['wltp_repetitions'],
            measured_capacity_ah=c['capacity_ah'],predicted_capacity_ah=predicted.tolist(),
            rmse_fraction=reports[c['id']]['rmse_fraction']))
    profile=dict(model_id=data['model_id'],qualification='candidate',native_installed=False,
        equation='C/C0=exp[-a*(Irms/7A)^b*(Qwltp/1000Ah)^p]; Qwltp=Nwltp*published_positive_Ah_per_profile',
        a=float(np.exp(fit.x[0])),b=float(fit.x[1]),power=float(fit.x[2]),
        training_cells=policy['fit'],final_cells=policy['final_validation'],final_validation_opened=False,
        source_observations=str(observations_path),source_observations_sha256=digest(observations_path),
        identity_evidence=str(identity_path),identity_sha256=digest(identity_path),
        initialization='Retained compatible nominal-exposure seed; charge-convention label corrected, input magnitudes unchanged.',
        retained_seed=str(seed_path),retained_seed_sha256=digest(seed_path),
        nominal_chamber_c=25.,nominal_capacity_ah=2.5,current_rms_support_a=[6.19,10.36],
        scope='Two fixed WLTP/characterization schedules only; no independent validation, thermal, SOC, or microscopic R1 qualification',
        unresolved=identity['unresolved'],
        limits=['RMS stress dependence is inferred from only two distinct input profiles and two cells',
                'Intervening characterization and rebalancing implicitly included; do not add independent calendar aging',
                'Published nominal input exposure needs raw current-log verification before final cross-protocol validation',
                'No nominal target lifetime, final capacity, or measured intermediate capacity enters a predictor'])
    save(output/'frozen-candidate.json',profile);save(output/'report.json',reports)
    save(output/'status.json',dict(kind='cycle_aging',model=data['model_id'],run=output.name,
        status='two-profile first pass complete',stage='A123 capacity vs nominal WLTP exposure and RMS current',
        x_axis_label='Publisher WLTP repetitions',holdout='206k physical cell remains sealed',
        assessment='Input-based provisional law; nominal versus actual current exposure unresolved',cases=curves))
    print(json.dumps(dict(parameters=profile,report=reports),indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('observations',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--seed',type=Path,default=Path('examples/battery-models/a123-anr26650m1-b-aging-v1.json'))
    args=parser.parse_args();run(args.observations,args.output,args.seed)
