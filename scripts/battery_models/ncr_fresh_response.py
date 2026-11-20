"""Fresh NCR18650B RTP25 electrical and cylindrical surface characterization.

The source logs linearly interpolated current: its charge counter verifies that
choice. Start at the declared full-charge rest before the first full discharge,
then keep the complete subsequent input with no SOC/thermal resets. 2_009 fit,
2_010 development; neither is an independent final cell.
"""
import argparse
import json
from pathlib import Path
import h5py
import numpy as np
from scipy.optimize import least_squares

from .ncr18650b import Source,MODEL,capacity_repeats,counter_throughput,phases
from .a123_electrical import rest_seed
from .characterization import SOC
from .electrical_campaign import row
from .multi_rc import solve,evaluate
from .shell_response import prepare,simulate,curve
from .sources import save,digest

GEOMETRY=dict(kind='cylinder',radius_m=.009,length_m=.065,wall_m=.0002,
    shell_density_kg_m3=7850.,shell_cp_j_kg_k=500.,shell_conductivity_w_m_k=15.,
    evidence='Nominal18650 envelope; steel0.2mm finite shell is a prior, not measured NCR material constants')


def source_row(source,cell,temperature=25):
    path=source.checked(cell)
    with h5py.File(path) as f:
        info=sorted(f['info'][:],key=lambda r:(float(r['startdatetime']),int(r['idtest'])))
        label=f'RTP{temperature:02}'.encode()
        matches=[r for r in info if r['expname']==label]
        if not matches:raise ValueError('Missing '+label.decode())
        ref=matches[0];g=f['tests'][f'test_{int(ref["idtest"]):04}']
        a={k:g[k][:] for k in ('test_time','current','voltage','temperature','stepindex','chargecap','dischargecap')}
    repeats=capacity_repeats(a)
    if len(repeats)!=2:raise ValueError('Fresh RTP needs both complete reference discharges')
    candidates=[(lo,hi) for lo,hi in phases(a['stepindex']) if a['test_time'][lo]<repeats[0]['start_s'] and
        a['test_time'][hi-1]>=repeats[0]['start_s']-1 and abs(a['current'][lo])<.01 and
        a['test_time'][hi-1]-a['test_time'][lo]>1200 and a['voltage'][lo]>4.1]
    if len(candidates)!=1:raise ValueError('Ambiguous full-charge rest boundary')
    start=candidates[0][0];t=a['test_time'][start:];i=a['current'][start:]
    if np.any(np.diff(t)<0):raise ValueError('Nonforward source time')
    q=np.r_[0.,np.cumsum(np.diff(t)*(i[:-1]+i[1:])/2)/3600]
    counter=counter_throughput(a['chargecap'])[0]-counter_throughput(a['dischargecap'])[0]
    error=float(max(abs(q-(counter[start:]-counter[start]))))
    if error>.002:raise ValueError('Incomplete linear-current input '+str(error)+' Ah')
    trace=dict(time=t-t[0],current=i,voltage=a['voltage'][start:],temperature_c=a['temperature'][start:],ah=q,
        current_interpolation='linear',source=str(path),source_sha256=digest(path))
    r=row(cell+f'/fresh-RTP{temperature:02}-full-charge-boundary',trace);r.update(geometry=GEOMETRY,radial_layers=24,
        counter_max_error_ah=error,initial_reference_capacity_ah=repeats[1]['capacity_ah'],reference_test=int(ref['idtest']))
    return r


def run(output):
    output.mkdir(parents=True,exist_ok=False)
    source=Source(Path('data/experiments/panasonic-ncr18650b-vvirtual-v1'),Path('data/model-registry/splits/panasonic-ncr18650b-vvirtual-v1-v1.json'))
    fit=source_row(source,'2_009');fit['weight']=1.;capacity=fit['initial_reference_capacity_ah']
    ocv,rest=rest_seed(fit['trace'],capacity)
    seed=dict(c20_discharge_capacity_ah=capacity,capacity_axis_kind='Initial training-cell1C capacity; legacy c20 evaluator key',
        soc=SOC.tolist(),ocv_v=ocv.tolist(),r0_ohm=[.05]*len(SOC),r1_ohm=.02,tau_s=30.)
    save(output/'plan.json',dict(model_id=MODEL,source=str(source.root),split=str(source.policy_path),split_sha256=digest(source.policy_path),
        training_cell='2_009',development_cell='2_010',final_cells_opened=False,geometry=GEOMETRY,
        input='Original first RTP25, declared full-charge rest onward, linear current checked against both counters',
        thermal='Finite steel casing and contents; observed initial equilibrium, fixed unlogged bath proxy',
        capacity='Training initial reference only; same fixed capacity in other-cell check',
        limits=['No source time shifts; relative clock starts at declared input boundary',
            'Finite shell material/thickness are priors; no unique material constants without measured ambient',
            'One fresh nominal25C electrical law; no claim of temperature/aging extrapolation',
            'Not a full lifetime or full initial RTP prefix replay']))
    for name in ('ncr_fresh_response.py','multi_rc.py','cell_thermal.py','shell_response.py','ncr18650b.py'):
        (output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    save(output/'electrical-seed.json',dict(seed=seed,rest_points=rest))
    model=solve([fit],seed,constrain_monotonic=True);model.update(model_id=MODEL,qualification='candidate',native_installed=False)
    save(output/'electrical-candidate.json',model)
    for k in ('base_matrix','target','states','matrix'):fit.pop(k,None)
    prepare([fit],model)
    status=dict(kind='thermal',model=MODEL,run=output.name,status='running',cases=[],stage='NCR fresh cylinder/shell fit',
        thermal_description='18650 finite steel casing and contents, linear measured current, no later temperature feedback',
        thermal_plot_title='NCR18650B: shell and contents',sensor_label='Calculated steel shell',bath_label='Initial-equilibrium bath proxy',holdout='All final physical cells excluded')
    evaluations=0
    def optimize(full,start):
        def residual(p):
            nonlocal evaluations
            out,_=simulate(p,fit);mask=fit['selected']&(True if full else ~fit['check'])
            parts=[(out['shell_k'][mask]-273.15-fit['trace']['temperature_c'][mask])/np.sqrt(mask.sum()),.1*np.diff(p[3:]),.02*p[3:]]
            evaluations+=1
            if evaluations%15==1:
                status.update(cases=[curve(fit,out)],evaluations=evaluations,current_parameters=p.tolist());save(output/'status.json',status)
            return np.concatenate(parts)
        opt=least_squares(residual,start,bounds=(np.r_[np.log([.8e6,.1,1.]),np.full(5,-.5)],np.r_[np.log([4e6,20.,200.]),np.full(5,.5)]),
            max_nfev=100,diff_step=1e-4,x_scale='jac')
        if not opt.success:raise ValueError('NCR fresh thermal convergence failed')
        return opt.x
    p=optimize(False,np.r_[np.log([2e6,1.,20.]),np.zeros(5)]);p=optimize(True,p)
    save(output/'frozen-candidate.json',dict(model_id=MODEL,qualification='candidate',native_installed=False,parameters=p.tolist(),geometry=GEOMETRY,
        electrical=str(output/'electrical-candidate.json'),electrical_sha256=digest(output/'electrical-candidate.json'),source_plan=str(output/'plan.json')))
    dev=source_row(source,'2_010');prepare([dev],model);reports=[];status['cases']=[]
    for role,r in [('fit',fit),('development_check',dev)]:
        out,_=simulate(p,r);fine,_=simulate(p,r,layers=48);e=out['shell_k']-273.15-r['trace']['temperature_c'];vm,_=evaluate(model,r['trace'])
        item=dict(id=r['id'],split=role,shell_rmse_k=float(np.sqrt(np.mean(e*e))),shell_max_abs_k=float(max(abs(e))),
            voltage=vm,radial_doubling_max_k=float(max(abs(out['shell_k']-fine['shell_k']))),
            thermal_max_residual_j=float(max(abs(out['residual_j']))),thermal_total_residual_j=float(sum(out['residual_j'])),
            counter_max_error_ah=r['counter_max_error_ah'],core_max_c=float(max(out['core_k'])-273.15))
        reports.append(item);status['cases'].append(curve(r,out));print(json.dumps(item),flush=True)
    save(output/'report.json',reports);status.update(status='conditional fresh shell and electrical candidate evaluated');save(output/'status.json',status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);run(p.parse_args().output)
