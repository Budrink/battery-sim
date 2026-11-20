"""Frozen all-age slow discharge AND recharge check, no additional fitting."""
import argparse
import json
from pathlib import Path
import numpy as np
from .oxford_aged_response import read_cells,aged_model
from .oxford_thermal import POLICY,MODEL
from .oxford import calibration_cells
from .shell_response import prepare,simulate,curve
from .multi_rc import evaluate
from .sources import save,digest


def run(profile,output):
    output.mkdir(parents=True,exist_ok=False)
    frozen=json.loads(profile.read_text());p=np.array(frozen['parameters'])
    base=json.loads(Path(frozen['retained_electrical']).read_text());base=base.get('parameters',base)
    thermal=json.loads(Path(frozen['retained_thermal']).read_text());aging=json.loads(Path(frozen['retained_capacity_law']).read_text());aging=aging.get('parameters',aging)
    fit,dev=calibration_cells(json.loads(POLICY.read_text()))
    save(output/'plan.json',dict(profile=str(profile),sha256=digest(profile),refit=False,
        scope='Every unsealed OCVdc+OCVch pair; no state reset at discharge/recharge boundary',final_cells_decoded=False))
    for name in ('oxford_aged_ocv_check.py','oxford_aged_response.py','shell_response.py','cell_thermal.py','multi_rc.py'):
        (output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    status=dict(kind='thermal',model=MODEL,run=output.name,status='running',cases=[],stage='Frozen slow discharge and recharge at every age',
        thermal_description='Finite pouch laminate/core; same frozen age-law and heat-transfer parameters.',
        thermal_plot_title='Kokam slow discharge/recharge surface',sensor_label='Calculated laminate',bath_label='Initial-equilibrium bath proxy',holdout='Final physical cells not read')
    save(output/'status.json',status)
    reports=[];rejected=[]
    for cell in fit+dev:
        rows,excluded=read_cells([cell],base,aging,ocv_pair_only=True);rejected+=excluded
        for row in rows:
            m=aged_model(base,p,row);prepare([row],m);out,_=simulate(np.array(thermal['parameters']),row)
            e=out['shell_k']-273.15-row['trace']['temperature_c'];v,_=evaluate(m,row['trace'])
            item=dict(id=row['id'],split='development_protocol' if cell in fit else 'development_other_cell',
                shell_rmse_k=float(np.sqrt(np.mean(e*e))),shell_max_abs_k=float(max(abs(e))),
                voltage_rmse_v=v['voltage_rmse_v'],voltage_max_abs_v=v['voltage_max_abs_v'],soc_min=v['soc_min'],soc_max=v['soc_max'],
                thermal_max_residual_j=float(max(abs(out['residual_j']))),thermal_total_residual_j=float(sum(out['residual_j'])))
            reports.append(item)
            if row['age']%1000==0:status['cases'].append(curve(row,out))
            status.update(stage=row['id'],completed=len(reports))
            if len(reports)%10==0:save(output/'report.json',reports);save(output/'status.json',status);print(len(reports),row['id'],item['shell_rmse_k'],flush=True)
            for key in ('_operator','_network','heat'):row.pop(key,None)
    save(output/'report.json',reports);save(output/'input-rejections.json',rejected)
    status.update(status='all admissible unsealed slow recharge pairs checked',parameters_unchanged=digest(profile)==json.loads((output/'plan.json').read_text())['sha256'])
    save(output/'status.json',status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('profile',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();run(a.profile,a.output)
