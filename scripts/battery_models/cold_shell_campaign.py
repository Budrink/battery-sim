"""Autonomous cold core/shell replay with retained model-specific impedances.

Keep warm core/casing capacities and internal transfer. Only chamber exchange
is fitted per cold setting, from original electrical training protocols. All
other unsealed protocols are checks; measured temperature never drives R(T).
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import minimize_scalar
from .electrical_campaign import source_rows
from .cell_thermal import network,effective_pouch,interval_operator,replay
from .polarization import _account
from .shell_response import curve
from .sources import save,digest


def electrical(group,row,core_k,entropy):
    a=row['trace'];t=a['time'];dt=np.diff(t);i=a['current'];soc=row['soc']
    reference=group.get('temperature_reference_c',row['nominal_c'])+273.15;delta=core_k-reference
    r0=np.interp(soc,group['soc'],group['r0_ohm'])*np.exp(-group.get('r0_alpha_per_k',0.)*delta)
    scale=group.get('instantaneous_current_scale_a');drive=i if scale is None else scale*np.arcsinh(i/scale)
    drop=r0*drive;heat=dt*i[1:]*drop[1:]
    alpha=np.interp(soc,np.linspace(0,1,5),entropy)*1e-3
    voltage=np.interp(soc,group['soc'],group['ocv_v'])+drop+alpha*delta
    branches=group.get('temperature_rc_branches')
    if branches is None:
        if 'rc_branches' in group:
            branches=[dict(r1_reference_ohm=b['resistance_ohm'],capacitance_f=b['capacitance_f']) for b in group['rc_branches']]
        else:
            branches=[dict(group,capacitance_f=group['polarization_capacitance_f'])]
    residual=0.
    for b in branches:
        if 'r1_ohm_by_soc' in b:
            r=np.exp(np.interp(soc,b['r1_soc'],np.log(b['r1_ohm_by_soc']))-b.get('r1_alpha_per_k',0.)*delta)
        else:
            rr=b.get('r1_reference_ohm',b.get('r1_ohm'));r=rr*np.exp(-b.get('r1_alpha_per_k',0.)*delta)
        c=b['capacitance_f'];decay=np.exp(-dt/(r[1:]*c));matrix=np.zeros((2,len(t)));matrix[0]=1.;matrix[1,:-1]=-decay
        v0=row['initial_current_a']*r[0]*(-np.expm1(-row['initial_elapsed_s']/(r[0]*c)))
        vp=solve_banded((1,0),matrix,np.r_[v0,r[1:]*i[1:]*(1-decay)],check_finite=False)
        acc=_account(t,i,vp,r[1:],c,'right_hold');heat+=acc['resistor_heat_j'];voltage+=vp
        residual=max(residual,float(max(abs(acc['residual_j']))))
    return dict(voltage_v=voltage,heat_j=heat,entropy_v_k=alpha,rc_residual_j=residual)


def simulate(logh,row,group,thermal,layers=24):
    a=row['trace'];t=a['time'];dt=np.diff(t);initial=float(a['temperature_c'][0]+273.15)
    key=(float(logh),layers)
    if row.get('_key')!=key:
        if isinstance(thermal.get('geometry'),dict):
            p=thermal['thermal_parameters'];net=network(thermal['geometry'],np.exp(p[0]),np.exp(p[1]),np.exp(logh),layers)
        else:
            p=thermal['parameters'];net=effective_pouch(np.exp(p[0]),np.exp(p[3]),np.exp(p[1]),np.exp(logh),layers)
        row.update(_key=key,_network=net,_operator=interval_operator(net,t))
    net=row['_network'];entropy=thermal['thermal_parameters'][3:] if 'thermal_parameters' in thermal else thermal['parameters'][4:]
    core=np.full(len(t),initial)
    for it in range(100):
        q=electrical(group,row,core,entropy)
        reverse=dt*a['current'][1:]*(core[:-1]+core[1:])/2*(q['entropy_v_k'][:-1]+q['entropy_v_k'][1:])/2
        out=replay(net,t,q['heat_j']+reverse,row['ambient_k'],initial,operator=row['_operator'])
        change=float(max(abs(out['core_k']-core)))
        if change<1e-6:break
        core=.5*(core+out['core_k'])
    if change>=1e-6:raise ValueError('Cold autonomous feedback did not converge')
    out.update(electrical=q,feedback_iterations=it+1)
    return out


def run(electrical_path,thermal_path,output):
    output.mkdir(parents=True,exist_ok=False)
    def unwrap(path):
        d=json.loads(path.read_text());return d['parameters'] if isinstance(d.get('parameters'),dict) else d
    profile=unwrap(electrical_path);thermal=unwrap(thermal_path)
    if profile['model_id']!=thermal['model_id']:raise ValueError('Same-model retained thermal and electrical seeds required')
    save(output/'plan.json',dict(model_id=profile['model_id'],seeds={str(p):digest(p) for p in (electrical_path,thermal_path)},
        selection='Existing HPPC+CC training only fit bath conductance; other complete unsealed histories check',
        limits=['Warm internal transfer/capacities retained; colder material changes not separately identified',
            'No measured temperature feedback after initial equilibrium; unknown bath held at initial surface',
            'Electrical source-SOC model replaced by integrated input charge after declared initial boundary',
            'Initial core gradients not measured; inferred R(T) used with predicted core, must be checked'],final_files_opened=False))
    for name in ('cold_shell_campaign.py','cell_thermal.py','electrical_campaign.py','polarization.py'):
        (output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    all_reports={};all_failures=[];fixtures={}
    status=dict(kind='thermal',model=profile['model_id'],run=output.name,status='running',cases=[],stage='Cold autonomous shell/core transfer',
        thermal_description='Warm internal thermal seed, cold positive impedance, fitted chamber exchange',
        thermal_plot_title=profile['model_id']+' cold shell',sensor_label='Predicted casing',bath_label='Initial-equilibrium proxy',holdout='All whole final tests excluded')
    for key,group in profile['temperature_groups'].items():
        nominal=float(key.replace('degC','').replace('n','-').strip())
        if nominal>10:continue
        try:train,checks,rejected=source_rows(profile['model_id'],profile,key)
        except ValueError as e:
            all_failures.append(dict(group=key,reason=str(e)));continue
        all_failures+=rejected;usable=[]
        for role,rows in [('fit',train),('development_check',checks)]:
            for row in rows:
                a=row['trace'];t=a['time'];i=a['current'];q=a['ah'][0]+np.r_[0.,np.cumsum(np.diff(t)*i[1:])/3600]
                error=float(max(abs(q-a['ah'])))
                reason=None
                if error>.01:reason='Incomplete current input '+str(error)+' Ah'
                elif np.min(a['temperature_c'])<a['temperature_c'][0]-5:reason='Unlogged bath transition: surface cools >5K below initial state'
                elif abs(a['temperature_c'][0]-nominal)>7:reason='Initial temperature outside nominal cold setting by >7K'
                if reason:
                    all_failures.append(dict(group=key,id=row['id'],reason=reason));continue
                a['ah']=q;row.update(soc=1+q/group['c20_discharge_capacity_ah'],role=role,ambient_k=float(a['temperature_c'][0]+273.15),nominal_c=nominal,counter_error_ah=error)
                usable.append(row)
        training=[r for r in usable if r['role']=='fit']
        if not training:
            all_failures.append(dict(group=key,reason='No complete training protocol'));continue
        bounds=np.log([1.,200.]) if isinstance(thermal.get('geometry'),dict) else np.log([.01,10.])
        def cost(logh):
            errors=[]
            for r in training:
                out=simulate(logh,r,group,thermal);mask=r['selected']&~r['check']
                errors.append(np.mean((out['shell_k'][mask]-273.15-r['trace']['temperature_c'][mask])**2))
            return float(np.mean(errors))
        try:
            fit=minimize_scalar(cost,bounds=bounds,method='bounded',options=dict(xatol=.01,maxiter=24))
            if not fit.success:raise ValueError('Cold bath fit did not converge')
            fixtures[key]=dict(log_boundary_conductance=float(fit.x),training_objective=float(fit.fun))
            reports=[]
            for r in usable:
                out=simulate(fit.x,r,group,thermal);e=out['shell_k']-273.15-r['trace']['temperature_c'];v=out['electrical']['voltage_v']-r['trace']['voltage']
                reports.append(dict(id=r['id'],split=r['role'],shell_rmse_k=float(np.sqrt(np.mean(e*e))),shell_max_abs_k=float(max(abs(e))),
                    voltage_rmse_v=float(np.sqrt(np.mean(v*v))),voltage_max_abs_v=float(max(abs(v))),counter_error_ah=r['counter_error_ah'],
                    thermal_max_residual_j=float(max(abs(out['residual_j']))),rc_max_residual_j=out['electrical']['rc_residual_j'],core_max_c=float(max(out['core_k'])-273.15)))
                status['cases'].append(curve(r,out))
                for k in ('_operator','_network','_key'):r.pop(k,None)
            all_reports[key]=reports;print(key,len(reports),'mean surface RMS',np.mean([r['shell_rmse_k'] for r in reports]),flush=True)
        except ValueError as e:all_failures.append(dict(group=key,reason=str(e)))
        status.update(stage=key+' assessed');save(output/'status.json',status);save(output/'report.json',all_reports);save(output/'input-rejections.json',all_failures)
    save(output/'frozen-candidate.json',dict(model_id=profile['model_id'],qualification='candidate',native_installed=False,fixture_groups=fixtures,
        retained_electrical=str(electrical_path),retained_thermal=str(thermal_path),source_plan=str(output/'plan.json')))
    status.update(status='all cold groups assessed; qualification remains per group');save(output/'status.json',status)
    save(output/'report.json',all_reports);save(output/'input-rejections.json',all_failures)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('electrical','thermal','output'):p.add_argument(name,type=Path)
    a=p.parse_args();run(a.electrical,a.thermal,a.output)
