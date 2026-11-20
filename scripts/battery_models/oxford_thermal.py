"""Kokam pouch: continuous discharge/charge shell thermal characterization.

Four original fit cells select coefficients. Two other physical development
cells and the full example drive check frozen coefficients. No shell target
feeds the predictor after initialization. Nominal40C is not a logged bath:
initial equilibrium is an explicit conditional fixture assumption.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from scipy.io import loadmat
from scipy.optimize import least_squares

from .oxford import calibration_cells
from .multi_rc import evaluate
from .shell_response import prepare,simulate,curve,ENTROPY_SOC
from .sources import save,digest

SOURCE=Path('data/experiments/kokam-oxford-v1/raw/Oxford_Battery_Degradation_Dataset_1.mat')
POLICY=Path('data/model-registry/splits/kokam-oxford-v1-v1.json')
MODEL='kokam-slpb533459h4'
GEOMETRY=dict(kind='pouch',width_m=.0335,length_m=.059,thickness_m=.00535,wall_m=.0001,
    shell_density_kg_m3=1800.,shell_cp_j_kg_k=1000.,shell_conductivity_w_m_k=.5,
    source='https://asset.conrad.com/media10/add/160267/c1/-/en/000206535DS01/datenblatt-206535-kokam.pdf',
    evidence='Kokam manufacturer envelope 33.5x59x5.35mm; 19+/-1g. Laminate0.1mm/rho/cp/k are disclosed priors, not steel.',
    conduction='Symmetric through-thickness slabs with independent finite laminate casing; broad-face convection only')


def read_cell(name,model):
    fit,dev=calibration_cells(json.loads(POLICY.read_text()))
    if name not in fit+dev:raise ValueError('Final cell excluded')
    raw=loadmat(SOURCE,variable_names=[name],simplify_cells=True)[name]['cyc0000']
    records=[]
    for key in ('C1dc','C1ch'):
        r=raw[key];clock=np.asarray(r['t'])*86400.;q=np.asarray(r['q'])/1000
        dt=np.diff(clock)
        if np.any(dt<=0):raise ValueError('Unresolved original clock')
        current=np.r_[np.diff(q)[0]/dt[0]*3600,np.diff(q)/dt*3600]
        records.append(dict(time=clock,current=current,voltage=np.asarray(r['v']),temperature_c=np.asarray(r['T'])))
    if not 0<=records[1]['time'][0]-records[0]['time'][-1]<1:
        raise ValueError('Unobserved discharge/charge gap; do not join')
    a={k:np.concatenate([r[k] for r in records]) for k in records[0]}
    # Epoch subtraction is only float precision management, not time alignment.
    epoch=float(a['time'][0]);a['time']-=epoch
    a['ah']=np.r_[0.,np.cumsum(np.diff(a['time'])*a['current'][1:])/3600]
    a.update(source_sha256=digest(SOURCE),current_interpolation='right_hold',original_epoch_seconds=epoch)
    return dict(id=name+'/fresh C1dc+C1ch',trace=a,geometry=GEOMETRY,radial_layers=24,
                nominal_ambient_c=40.,description='Pouch laminate sensor; continuous discharge and recharge, no thermal/SOC reset at the join')


def example(model):
    path=SOURCE.with_name('ExampleDC_C1.mat');raw=loadmat(path,simplify_cells=True)['ExampleDC_C1']
    t=np.r_[raw['ch']['t'],raw['dc']['t']];i=np.r_[raw['ch']['i'],raw['dc']['i']]/1000
    v=np.r_[raw['ch']['v'],raw['dc']['v']];temp=np.r_[raw['ch']['T'],raw['dc']['T']]
    if abs(i[0])>1e-6 or np.any(np.diff(t)<0):raise ValueError('Unresolved example boundary')
    soc=float(np.interp(v[0],model['ocv_v'],model['soc']));q=np.r_[0.,np.cumsum(np.diff(t)*i[1:])/3600]
    return dict(id='ExampleDC_C1/whole charge+drive',geometry=GEOMETRY,radial_layers=24,
        description='Frozen thermal and electrical parameters; initial SOC from first resting voltage only',
        trace=dict(time=t,current=i,voltage=v,temperature_c=temp,ah=q+(soc-1)*model['c20_discharge_capacity_ah'],
                   source_sha256=digest(path),current_interpolation='right_hold'))


def run(electrical,output,frozen=None):
    output.mkdir(parents=True,exist_ok=False);model=json.loads(electrical.read_text());model=model.get('parameters',model)
    if model['model_id']!=MODEL:raise ValueError('Wrong model')
    fit,dev=calibration_cells(json.loads(POLICY.read_text()))
    for name in ('oxford_thermal.py','shell_response.py','cell_thermal.py','polarization.py','multi_rc.py'):
        (output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    save(output/'plan.json',dict(model_id=MODEL,geometry=GEOMETRY,source=str(SOURCE),source_sha256=digest(SOURCE),
        electrical=str(electrical),electrical_sha256=digest(electrical),split=str(POLICY),split_sha256=digest(POLICY),
        fit_cells=fit,development_cells=dev,final_cells_decoded=False,
        unchanged_thermal_profile=str(frozen) if frozen else None,
        unchanged_thermal_profile_sha256=digest(frozen) if frozen else None,
        initial_boundary='First measured surface used once as uniform initial state and constant unlogged bath proxy',
        current='Source charge/time interval mean; original MATLAB-day clock converted to seconds; full C1dc+C1ch joined',
        source_heat='Fixed electrical I²R and passive RC resistor losses plus signed I*T*dU/dT, no arbitrary heat gain',
        qualification='Conditional shell-response candidate, not measured ambient or identified laminate/material constants'))
    rows=prepare([read_cell(n,model) for n in fit],model)
    status=dict(kind='thermal',model=MODEL,run=output.name,status='running',cases=[],stage='Pouch core/laminate and heat exchange',
        thermal_description='Kokam pouch: finite through-thickness contents + laminate heat capacity; not a steel cylinder.',
        thermal_plot_title='Kokam: measured surface, laminate and contents',sensor_label='Calculated laminate surface',
        measured_label='Measured surface',bath_label='Initial equilibrium bath proxy',holdout='Original final cells not decoded')
    save(output/'status.json',status)
    link=Path('data/calibration/model-electrical-live/status.json');tmp=link.with_name('status.kokam-thermal.tmp')
    tmp.unlink(missing_ok=True);tmp.symlink_to((output/'status.json').resolve());tmp.replace(link)
    last=0.;evaluations=0
    def publish(p,collection):
        status['cases']=[curve(r,simulate(p,r)[0]) for r in collection];status['evaluations']=evaluations
        save(output/'status.json',status)
    def fit_model(full,initial):
        def residual(p):
            nonlocal last,evaluations
            parts=[]
            for r in rows:
                out,_=simulate(p,r);mask=r['selected']&(True if full else ~r['check'])
                parts.append((out['shell_k'][mask]-273.15-r['trace']['temperature_c'][mask])/np.sqrt(mask.sum()))
            parts.extend([.1*np.diff(p[3:]),.02*p[3:]])
            evaluations+=1
            if time.monotonic()-last>15:publish(p,rows);last=time.monotonic()
            return np.concatenate(parts)
        result=least_squares(residual,initial,bounds=(np.r_[np.log([.8e6,.05,1.]),np.full(5,-.5)],
            np.r_[np.log([4e6,10.,200.]),np.full(5,.5)]),max_nfev=100,x_scale='jac',diff_step=1e-4)
        if not result.success:raise ValueError('Pouch thermal fit did not converge')
        return result.x
    start=np.r_[np.log([2e6,.5,10.]),np.zeros(5)]
    p=fit_model(False,start) if frozen is None else np.array(json.loads(frozen.read_text())['parameters'])
    check=[]
    for r in rows:
        out,_=simulate(p,r);mask=r['selected']&r['check'];check.append(float(np.sqrt(np.mean((out['shell_k'][mask]-273.15-r['trace']['temperature_c'][mask])**2))))
    if frozen is None:p=fit_model(True,p)
    frozen=dict(model_id=MODEL,qualification='candidate',native_installed=False,geometry=GEOMETRY,parameters=p.tolist(),
        contents_volumetric_capacity_j_m3_k=float(np.exp(p[0])),contents_conductivity_w_m_k=float(np.exp(p[1])),
        fixture_h_w_m2_k=float(np.exp(p[2])),entropy_soc=ENTROPY_SOC.tolist(),entropy_mv_k=p[3:].tolist(),
        training_block_rmse_k=check,electrical=str(electrical),electrical_sha256=digest(electrical),
        source_plan=str(output/'plan.json'),ambient_measured=False,geometry_layers=24,
        limits=['Laminate properties are priors; source has nominal bath only','Initial-state conditioned shell response; small heating limits identifiability','Fresh only; no aging or native thermal qualification'])
    save(output/'frozen-candidate.json',frozen)
    checks=prepare([read_cell(n,model) for n in dev]+[example(model)],model)
    report=[]
    for role,collection in (('fit',rows),('development_check',checks)):
        for r in collection:
            out,net=simulate(p,r);fine,_=simulate(p,r,layers=48);error=out['shell_k']-273.15-r['trace']['temperature_c'];voltage,_=evaluate(model,r['trace'])
            item=dict(id=r['id'],split=role,shell_rmse_k=float(np.sqrt(np.mean(error**2))),shell_max_abs_k=float(max(abs(error))),
                core_max_c=float(max(out['core_k'])-273.15),shell_capacity_j_k=float(net['capacity'][-1]),contents_capacity_j_k=float(sum(net['capacity'][:-1])),
                thermal_max_residual_j=float(max(abs(out['residual_j']))),thermal_total_residual_j=float(sum(out['residual_j'])),
                radial_doubling_shell_max_change_k=float(max(abs(out['shell_k']-fine['shell_k']))),
                dissipative_heat_j=float(sum(r['heat']['heat_j'])),reversible_heat_j=float(sum(out['reversible_heat_j'])),
                boundary_out_j=float(sum(out['boundary_out_j'])),stored_change_j=float(sum(out['stored_change_j'])),
                voltage_rmse_v=voltage['voltage_rmse_v'],voltage_max_abs_v=voltage['voltage_max_abs_v'],
                soc_min=voltage['soc_min'],soc_max=voltage['soc_max'])
            report.append(item);print(json.dumps(item),flush=True)
    save(output/'report.json',report)
    status.update(status='conditional fresh pouch response evaluated',assessment='Surface fit and independent geometry refinement checked; initial-equilibrium boundary, not native qualification')
    publish(p,rows+checks)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('electrical',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--frozen',type=Path)
    a=p.parse_args();run(a.electrical,a.output,a.frozen)
