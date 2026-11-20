"""A123 shell-temperature fit with finite cylindrical contents and casing.

Electrical losses are frozen and accounted, not multiplied by a thermal gain.
Ambient is NOT logged: first surface sample is an explicit equilibrium boundary
assumption, held constant thereafter. This remains fixture-conditional evidence.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import least_squares

from .a123_electrical import extract, MODEL
from . import shell_response
from .multi_rc import evaluate
from .sources import save, digest

GEOMETRY=dict(kind='cylinder',radius_m=.013,length_m=.065,wall_m=.00025,
    shell_density_kg_m3=7850.,shell_cp_j_kg_k=500.,shell_conductivity_w_m_k=15.,
    evidence='26650 nominal envelope; wall thickness and steel properties are disclosed priors, not source measurements',
    contents_anisotropy='isotropic effective conductivity; axial/radial anisotropy unobserved')
ENTROPY_SOC=np.linspace(0,1,5)


def prepare(rows,model):
    for r in rows:r['geometry']=GEOMETRY
    return shell_response.prepare(rows,model)


def simulate(p,row,layers=None):
    row.setdefault('geometry',GEOMETRY)
    return shell_response.simulate(p,row,layers)


def run(electrical,output,prior=None,layers=48):
    output.mkdir(parents=True,exist_ok=False)
    model=json.loads(electrical.read_text());model=model.get('parameters',model)
    if model['model_id']!=MODEL:raise ValueError('Wrong cell model')
    for name in ('a123_thermal.py','shell_response.py','cell_thermal.py','a123_electrical.py','multi_rc.py','polarization.py'):
        (output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    save(output/'plan.json',dict(model_id=MODEL,electrical=str(electrical),electrical_sha256=digest(electrical),
        geometry=GEOMETRY,radial_layers=layers,retained_thermal_seed=str(prior) if prior else None,
        retained_thermal_seed_sha256=digest(prior) if prior else None,
        training='95k fresh HPPC + 1Ca; 300s withheld fit blocks select entropy family',
        development='95k 1Cb; 300k fresh HPPC and both 1C discharges',final_validation_opened=False,
        boundary='No measured ambient: first surface sample used as constant ambient and uniform initial state, no later target feedback',
        parameters=['contents volumetric heat capacity','effective conductivity','fixture convection coefficient','SOC entropy coefficient'],
        heat='Frozen I²R plus RC resistor losses plus explicit signed reversible I*T*dU/dT; no fitted heat multiplier',
        limits=['Low thermal excitation, unknown ambient and casing thickness: conditional candidate only',
                'Entropy inferred jointly, not independently measured; no gas/chemistry coefficients',
                'Initial electrical RC and thermal equilibrium assumed; no native promotion']))
    rows=prepare(extract('95k km case','951',output),model)
    for r in rows:r['radial_layers']=layers
    training=[r for r in rows if r['family']!='Cap_1Cb']
    status=dict(kind='thermal',model=MODEL,run=output.name,status='running',stage='Finite cylinder + casing thermal calibration',
        thermal_description=f'A123 cylinder: {layers} contents annuli + finite steel casing. Shell sensor; initial-equilibrium ambient assumption.',
        thermal_plot_title='A123: measured shell, calculated shell and contents',sensor_label='Calculated shell',
        measured_label='Measured surface',bath_label='Assumed ambient from initial equilibrium',cases=[],holdout='206k physical cell sealed')
    save(output/'status.json',status)
    link=Path('data/calibration/model-electrical-live/status.json');temp=link.with_name('status.thermal.tmp')
    temp.unlink(missing_ok=True);temp.symlink_to((output/'status.json').resolve());temp.replace(link)
    last=0.;evaluations=0
    def publish(p,collection):
        curves=[]
        for r in collection:
            out,_=simulate(p,r);a=r['trace'];ids=np.unique(np.linspace(0,len(a['time'])-1,min(1600,len(a['time']))).astype(int))
            curves.append(dict(id=r['id'],description='Shell target; core predicted; ambient assumed, not measured',
                time_s=a['time'][ids].tolist(),current_a=a['current'][ids].tolist(),
                measured_c=a['temperature_c'][ids].tolist(),predicted_c=(out['shell_k'][ids]-273.15).tolist(),
                core_c=(out['core_k'][ids]-273.15).tolist(),bath_c=[r['ambient_k']-273.15]*len(ids)))
        status.update(cases=curves,evaluations=evaluations,parameters=dict(bath_h_w_per_m2_k=float(np.exp(p[2]))))
        save(output/'status.json',status)
    def fit(entropy,full,initial):
        def residual(x):
            nonlocal evaluations,last
            p=x if entropy else np.r_[x,np.zeros(5)]
            parts=[]
            for r in training:
                out,_=simulate(p,r);mask=r['selected']&(True if full else ~r['check'])
                parts.append((out['shell_k'][mask]-273.15-r['trace']['temperature_c'][mask])/np.sqrt(mask.sum()))
            if entropy:parts.extend([.1*np.diff(p[3:]),.02*p[3:]])
            evaluations+=1
            if time.monotonic()-last>10:publish(p,training);last=time.monotonic()
            return np.concatenate(parts)
        lower=np.r_[np.log([.8e6,.05,1.]),np.full(5,-.5)]
        upper=np.r_[np.log([4e6,20.,200.]),np.full(5,.5)]
        count=8 if entropy else 3
        result=least_squares(residual,initial[:count],bounds=(lower[:count],upper[:count]),max_nfev=150,x_scale='jac',diff_step=1e-4)
        if not result.success:raise ValueError('Thermal fit did not converge')
        return result.x if entropy else np.r_[result.x,np.zeros(5)]
    initial=np.r_[np.log([2e6,1.,10.]),np.zeros(5)] if prior is None else np.array(json.loads(prior.read_text())['parameters'])
    history=[];best=None
    for entropy in ((False,True) if prior is None else (True,)):
        p=fit(entropy,False,initial)
        errors=[]
        for r in training:
            out,_=simulate(p,r);mask=r['selected']&r['check']
            errors.append(np.mean((out['shell_k'][mask]-273.15-r['trace']['temperature_c'][mask])**2))
        score=float(np.sqrt(np.mean(errors)));history.append(dict(entropy=entropy,training_block_rmse_k=score,parameters=p.tolist()))
        if best is None or score<best[0]:best=(score,entropy,p)
    _,entropy,start=best;p=fit(entropy,True,start)
    frozen=dict(model_id=MODEL,qualification='candidate',native_installed=False,geometry=GEOMETRY,
        contents_volumetric_capacity_j_m3_k=float(np.exp(p[0])),contents_conductivity_w_m_k=float(np.exp(p[1])),
        fixture_h_w_m2_k=float(np.exp(p[2])),entropy_soc=ENTROPY_SOC.tolist(),entropy_mv_k=p[3:].tolist(),
        parameters=p.tolist(),selection=history,radial_layers=layers,electrical=str(electrical),electrical_sha256=digest(electrical),
        scope='Fresh 25C nominal chamber; conditional initial-equilibrium boundary, shell observation',
        geometry_qualified=False,ambient_measured=False,source_plan=str(output/'plan.json'))
    save(output/'frozen-candidate.json',frozen)
    checks=[r for r in rows if r['family']=='Cap_1Cb']+prepare(extract('300k km case','950',output),model)
    for r in checks:r['radial_layers']=layers
    reports=[]
    for role,collection in (('fit',training),('development_check',checks)):
        for r in collection:
            out,net=simulate(p,r);fine,_=simulate(p,r,layers=2*layers)
            error=out['shell_k']-273.15-r['trace']['temperature_c']
            voltage,_=evaluate(model,r['trace'])
            report=dict(id=r['id'],split=role,shell_rmse_k=float(np.sqrt(np.mean(error**2))),shell_max_abs_k=float(max(abs(error))),
                core_range_c=[float(min(out['core_k'])-273.15),float(max(out['core_k'])-273.15)],
                measured_range_c=[float(min(r['trace']['temperature_c'])),float(max(r['trace']['temperature_c']))],
                thermal_max_interval_residual_j=float(max(abs(out['residual_j']))),
                thermal_total_residual_j=float(sum(out['residual_j'])),
                dissipative_heat_j=float(sum(r['heat']['heat_j'])),reversible_heat_j=float(sum(out['reversible_heat_j'])),
                boundary_out_j=float(sum(out['boundary_out_j'])),stored_change_j=float(sum(out['stored_change_j'])),
                radial_layers=layers,radial_doubling_shell_max_change_k=float(max(abs(out['shell_k']-fine['shell_k']))),
                shell_capacity_j_k=float(net['capacity'][-1]),contents_capacity_j_k=float(sum(net['capacity'][:-1])),
                voltage_rmse_v=voltage['voltage_rmse_v'],rc_residual_j=r['heat']['rc_residual_j'])
            reports.append(report);print(json.dumps(report),flush=True)
    save(output/'report.json',reports)
    status.update(status='conditional thermal candidate evaluated',assessment='No measured ambient; finite shell/core and energy checked; not native or independently qualified')
    publish(p,training+checks)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('electrical',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--prior',type=Path);p.add_argument('--layers',type=int,default=48)
    a=p.parse_args();run(a.electrical,a.output,a.prior,a.layers)
