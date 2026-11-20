"""Resolve the declared CC/CV input further, with frozen coupled parameters."""
import argparse
import json
from pathlib import Path
import numpy as np
from .coupled_charge_pairs import JOBS,join_drive_charge
from .mcmaster_charge import read_charge
from .warm_shell_feedback import source_row,simulate
from .splits import Policy
from .sources import save,digest


def run(campaign,output):
    output.mkdir(parents=True,exist_ok=False);reports=json.loads((campaign/'report.json').read_text());result=[]
    for profile_name,thermal_name in JOBS[:2]:
        profile_path=Path('examples/battery-models')/(profile_name+'.json');w=json.loads(profile_path.read_text());profile=w.get('parameters',w)
        thermal_path=Path('data/calibration')/thermal_name/'frozen-candidate.json';thermal=json.loads(thermal_path.read_text())
        case=next(r for r in reports if r['model_id']==profile['model_id'] and r['substantial_recharge']);group=profile['temperature_groups'][case['group']]
        root=Path(profile['source']);policy=Policy(Path(profile['split_policy']['path']),root,profile['model_id']);manifest=json.loads((root/'source-manifest.json').read_text());manifest['root']=str(root)
        first,last=case['id'].split(' + ');drive=next(root.rglob(first));charge=next(root.rglob(last));policy.allow_calibration_read(drive);policy.allow_calibration_read(charge)
        previous=None
        for step in (1.,.5,.25):
            r=source_row(drive,profile,group,thermal['geometry']);b=read_charge(charge,manifest,step)
            r['trace'],_=join_drive_charge(r['trace'],b,case['gap_s'],group['c20_discharge_capacity_ah'])
            out,_=simulate(np.array(thermal['thermal_parameters']),r,thermal['electrical']);t=r['trace']['time']
            item=dict(model_id=profile['model_id'],step_s=step,counter_error_ah=b['counter_max_error_ah'],thermal_max_residual_j=float(max(abs(out['residual_j']))))
            if previous is not None:item['shell_max_change_previous_k']=float(max(abs(np.interp(previous[0],t,out['shell_k'])-previous[1])))
            previous=(t,out['shell_k']);result.append(item);print(item,flush=True)
        save(output/(profile['model_id']+'-inputs.json'),dict(profile=str(thermal_path),sha256=digest(thermal_path),case=case))
    save(output/'report.json',result);(output/'source.py').write_bytes(Path(__file__).read_bytes())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('campaign',type=Path);p.add_argument('output',type=Path);a=p.parse_args();run(a.campaign,a.output)
