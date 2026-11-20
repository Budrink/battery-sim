"""Five initial NCR temperature characterizations across all unsealed cells.

25C frozen seed retained; other temperatures fit electrical training cell2_009
and chamber exchange only. Core/casing capacities and internal transfer remain
the learned25C model. Other physical cells never select these parameters.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from scipy.optimize import minimize_scalar
from .ncr_fresh_response import source_row
from .ncr18650b import Source,MODEL
from .multi_rc import solve,evaluate
from .shell_response import prepare,simulate,curve
from .sources import save,digest


def run(prior_run,output):
    output.mkdir(parents=True,exist_ok=False)
    root=Path('data/experiments/panasonic-ncr18650b-vvirtual-v1');policy=Path('data/model-registry/splits/panasonic-ncr18650b-vvirtual-v1-v1.json')
    source=Source(root,policy);prior=json.loads((prior_run/'frozen-candidate.json').read_text());base=json.loads((prior_run/'electrical-candidate.json').read_text())
    models={25:(base,np.array(prior['parameters']))};failures=[]
    save(output/'plan.json',dict(model_id=MODEL,prior=str(prior_run),prior_sha256=digest(prior_run/'frozen-candidate.json'),
        temperatures_c=[5,15,25,35,45],training_cell='2_009',other_cells='All original unsealed cells, development only',
        thermal='Retained finite18650steel, core capacity and k; only fixture h fitted per setting; entropy frozen25C',
        capacity='Each temperature uses initial training-cell measured reference capacity, same value across other cells',
        final_cells_opened=False,scope='First complete declared full-charge boundary inside first matching RTP; not lifetime or preceding conditioning replay'))
    for name in ('ncr_temperature_campaign.py','ncr_fresh_response.py','multi_rc.py','shell_response.py','cell_thermal.py','polarization.py'):
        (output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    status=dict(kind='thermal',model=MODEL,run=output.name,status='running',cases=[],stage='Five initial temperature settings, same cylinder/shell',
        thermal_description='NCR18650B finite shell; temperature-specific electrical law; shared internal thermal properties',
        thermal_plot_title='NCR initial temperature campaign',sensor_label='Calculated shell',bath_label='Initial equilibrium proxy',holdout='Whole final physical cells sealed')
    for temperature in (5,15,35,45):
        folder=output/f'{temperature:02}C';folder.mkdir()
        try:
            r=source_row(source,'2_009',temperature);r['weight']=1.
            seed=dict(base,c20_discharge_capacity_ah=r['initial_reference_capacity_ah'])
            model=solve([r],seed,constrain_monotonic=True)
            model.update(model_id=MODEL,temperature_c=temperature,qualification='candidate',native_installed=False)
            for k in ('base_matrix','matrix','target','states'):r.pop(k,None)
            p=np.array(prior['parameters']);prepare([r],model)
            def cost(logh):
                trial=p.copy();trial[2]=logh;out,_=simulate(trial,r);mask=r['selected']&~r['check']
                return float(np.mean((out['shell_k'][mask]-273.15-r['trace']['temperature_c'][mask])**2))
            fit=minimize_scalar(cost,bounds=np.log([1.,200.]),method='bounded',options=dict(xatol=.005))
            if not fit.success:raise ValueError('Fixture fit failed')
            p[2]=fit.x;models[temperature]=(model,p)
            save(folder/'frozen-candidate.json',dict(model_id=MODEL,electrical=model,thermal_parameters=p.tolist(),qualification='candidate',native_installed=False,
                internal_thermal_seed=str(prior_run/'frozen-candidate.json'),fit_cell='2_009',training_shell_rmse_k=float(np.sqrt(fit.fun))))
            print('frozen',temperature,'h',np.exp(p[2]),flush=True)
        except (ValueError,KeyError) as e:failures.append(dict(cell='2_009',temperature_c=temperature,stage='fit',reason=str(e)))
    pending={r['physical_cell'] for r in source.policy['files'] if r['role']!='final_validation'}
    total_cells=len(pending)
    reports=[];deadline=time.monotonic()+6*3600
    while pending:
        source=Source(root,policy);ready={cell for cell in pending if source.files[source.rows[cell]['path']]['status']=='verified'}
        for cell in sorted(ready):
            for temperature,(model,p) in models.items():
                try:
                    r=source_row(source,cell,temperature);prepare([r],model);out,_=simulate(p,r)
                    error=out['shell_k']-273.15-r['trace']['temperature_c'];vm,_=evaluate(model,r['trace'])
                    item=dict(cell=cell,temperature_c=temperature,split='fit' if cell=='2_009' else 'development_check',
                        shell_rmse_k=float(np.sqrt(np.mean(error*error))),shell_max_abs_k=float(max(abs(error))),
                        voltage_rmse_v=vm['voltage_rmse_v'],voltage_max_abs_v=vm['voltage_max_abs_v'],soc_min=vm['soc_min'],soc_max=vm['soc_max'],
                        counter_max_error_ah=r['counter_max_error_ah'],core_max_c=float(max(out['core_k'])-273.15),
                        thermal_max_residual_j=float(max(abs(out['residual_j']))),rc_max_residual_j=r['heat']['rc_residual_j'])
                    reports.append(item)
                    if cell in ('2_009','2_010','2_021','2_099'):status['cases'].append(curve(r,out))
                    del r,out
                except (ValueError,KeyError) as e:failures.append(dict(cell=cell,temperature_c=temperature,stage='replay',reason=str(e)))
            pending.remove(cell)
            status.update(stage='Initial characterizations '+cell,completed_cells=total_cells-len(pending),pending_cells=len(pending))
            save(output/'status.json',status);save(output/'report.json',reports);save(output/'input-rejections.json',failures)
            print(cell,'reports',len(reports),'failures',len(failures),'pending',len(pending),flush=True)
        if pending:
            if time.monotonic()>deadline:raise TimeoutError('Unacquired source cells remain; progress preserved')
            time.sleep(5)
    status.update(status='All accessible unsealed initial characterizations assessed');save(output/'status.json',status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('prior_run',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();run(a.prior_run,a.output)
