"""First measured thermal screen, gated on cylindrical CUDA qualification.

Fit only the oil-bath film coefficient. Freeze the FSRI material thermal prior
and the fresh measured 10 ms resistance; do not absorb missing electrochemical
heat into aging or secretly replace measured surface T by contents T.
This is a conditioned low-temperature window, not lifetime validation.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from scipy.optimize import minimize_scalar
from .thermal_network import ThermalNetwork
from .thermal_status import case, publish


def read_columns(path, columns):
    with path.open() as stream:
        reader=csv.DictReader(stream,delimiter=';')
        if not set(columns).issubset(reader.fieldnames):
            raise ValueError(f'Missing columns {set(columns)-set(reader.fieldnames)} in {path}')
        data=np.array([[float(row[k]) for k in columns] for row in reader])
    finite=np.isfinite(data).all(axis=1)
    quality=dict(source_rows=len(data),nonfinite_rows=int((~finite).sum()))
    data=data[finite]
    # Identical timestamps sometimes occur after reconstruction; do not silently
    # drop conflicting observations or reverse time for a better fit.
    if np.any(np.diff(data[:,0])<=0):raise ValueError('Nonmonotone source timestamps need review')
    return data,quality


def calibrate(cell_path,pool_path,pulse_path,qualification,output):
    checked=json.loads((qualification/'checks.json').read_text())
    if checked['status']!='passed':raise ValueError('Native cylinder thermal qualification required')
    mesh=json.loads((qualification/'base-cuda.json').read_text())
    data,cell_quality=read_columns(cell_path,['timestamp_s','i_raw_A','t_cell_degC'])
    # Publisher's LOG_AGE uses seconds since 2022-10-12 16:45 UTC;
    # POOL_LOG uses Unix time. This is documented clock conversion, no fitted shift.
    data[:,0]+=1665593100.
    pool,pool_quality=read_columns(pool_path,['timestamp','t_pool_meas_degC'])
    # Select by continuity and imposed current only, never by fit residual.
    cuts=np.r_[0,np.flatnonzero(np.diff(data[:,0])>90)+1,len(data)]
    window=None
    for lo,hi in zip(cuts,cuts[1:]):
        segment=data[lo:hi]
        if len(segment)<2 or segment[-1,0]-segment[0,0]<21600:continue
        active=np.flatnonzero(abs(segment[:,1])>=2.5)
        if not len(active):continue
        start=max(segment[0,0],segment[active[0],0]-3600.)
        if start<pool[0,0] or start+21600>min(pool[-1,0],segment[-1,0]):continue
        window=segment[(segment[:,0]>=start)&(segment[:,0]<=start+21600)];break
    if window is None:raise ValueError('No continuous six-hour cycling window with pool coverage')
    absolute=window[:,0];times=absolute-absolute[0];current=window[:,1]
    measured=window[:,2]+273.15
    bath=np.interp(absolute,pool[:,0],pool[:,1])+273.15
    selected_pool=pool[(pool[:,0]>=absolute[0])&(pool[:,0]<=absolute[-1])]
    if len(selected_pool)<2 or np.max(np.diff(selected_pool[:,0]))>90:
        raise ValueError('Bath gap must not be interpolated through')
    with pulse_path.open() as f:
        pulses=[row for row in csv.DictReader(f)
                if float(row['at_room_temperature'])==1 and float(row['after_charge'])==1
                and 20<=float(row['temperature_c'])<=30]
    if not pulses:raise ValueError('No comparable fresh RT / after-charge resistance observation')
    resistance=float(pulses[0]['resistance_10ms_ohm'])
    # Initial homogeneous T is a conditioned state; discard an explicit hour
    # of thermal relaxation from scoring. No future observation is an input.
    initial=measured[0];fit=(times>=3600)&(times<=14400);hold=times>14400
    if min(fit.sum(),hold.sum())<50:raise ValueError('Insufficient thermal observations')
    output.mkdir(parents=True,exist_ok=False)
    policy=dict(status='thermal candidate only',kind='conditioned six-hour fresh-cell window',
                source_quality=dict(cell=cell_quality,pool=pool_quality),
                inputs={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [cell_path,pool_path,pulse_path]},
                native_qualification=str(qualification),absolute_start_timestamp_s=float(absolute[0]),
                cell_log_epoch_unix_s=1665593100.,clock_source='KIT Data Structure v05.3 LOG_AGE definition',
                warmup_s=3600,fit_end_s=14400,temperature_observation='KIT surface sensor combination',
                free_parameters=['bath_h_w_per_m2_k'],bounds=[5.,1000.],
                resistance_ohm=resistance,resistance_source='first measured RT 50% SOC 10ms pulse',
                frozen='FSRI059 contents/shell capacities, k and complete contents-contact law',
                limits='No entropic or polarization heat; no chemical aging fitted; coarse LOG_AGE I interpolated linearly')
    (output/'policy.json').write_text(json.dumps(policy,indent=2)+'\n')
    history=[];best=[float('inf')];started=time.monotonic()
    def evaluate(log_h):
        h=float(np.exp(log_h));network=ThermalNetwork(mesh,bath_scale=h/100.)
        predicted=network.replay(times,current,bath,resistance,initial)
        if np.max(predicted)>373.15:raise ValueError('Intact low-temperature model domain exceeded')
        residual=network.sensor(predicted)-measured
        score=float(np.sqrt(np.mean(residual[fit]**2)))
        history.append(dict(evaluation=len(history)+1,h_w_per_m2_k=h,fit_rmse_k=score))
        if score<best[0]:
            best[0]=score
            publish(output,status='running',stage='Physical thermal fit: oil-bath exchange; fixed native cylindrical material prior',
                    cases=[case(network,times,predicted,current,bath,cell_path.stem,
                           'Measured KIT shell NTC versus physical steel casing. First hour is initial-state warmup; chemistry not fitted.',measured)],
                    assessment=f'Fit RMSE {score:.3f} K; evaluation {len(history)}; {time.monotonic()-started:.1f}s. Temporal check withheld until freeze.',
                    parameters=dict(bath_h_w_per_m2_k=h,resistance_ohm=resistance))
        return score
    result=minimize_scalar(evaluate,bounds=np.log([5.,1000.]),method='bounded',options={'xatol':.005,'maxiter':35})
    h=float(np.exp(result.x))
    (output/'frozen-candidate.json').write_text(json.dumps(dict(bath_h_w_per_m2_k=h,resistance_ohm=resistance,
        success=bool(result.success),status='thermal candidate; not HG2 material promotion'),indent=2)+'\n')
    network=ThermalNetwork(mesh,bath_scale=h/100.)
    predicted=network.replay(times,current,bath,resistance,initial);residual=network.sensor(predicted)-measured
    scores={key:dict(rmse_k=float(np.sqrt(np.mean(residual[mask]**2))),max_abs_k=float(np.max(abs(residual[mask]))))
            for key,mask in [('fit',fit),('later_time_check',hold)]}
    report=dict(status='completed thermal screen',scores=scores,evaluations=history,wall_s=time.monotonic()-started,
                calibration_complete=False,reason='Requires fresh native replay at fitted boundary and other-cell verification before aging fit')
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    np.savez_compressed(output/'trajectory.npz',absolute_timestamp_s=absolute,time_s=times,current_a=current,
                        bath_k=bath,measured_k=measured,predicted_k=predicted)
    publish(output,status='thermal candidate computed',stage='Measured thermal screen; awaiting native candidate replay and other-cell verification',
            cases=[case(network,times,predicted,current,bath,cell_path.stem,policy['limits'],measured)],
            assessment=f'Fit {scores["fit"]["rmse_k"]:.3f} K; later-time check {scores["later_time_check"]["rmse_k"]:.3f} K. Aging parameters unchanged.',
            parameters=dict(bath_h_w_per_m2_k=h,resistance_ohm=resistance))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['cell','pool','pulses','qualification','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();calibrate(a.cell,a.pool,a.pulses,a.qualification,a.output)
