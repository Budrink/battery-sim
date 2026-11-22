"""Check the dynamic-temperature electrical observation on aged references.

Only first repeats identify Q/transport/R. Second repeats use those frozen
coordinates and their original current/temperature boundaries. These are
conditional observation tests, not a fitted lifetime aging law.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .ncr_diffusion_data import load
from .ncr_thermal_inputs import BASE
from .ncr_frozen_campaign import POLICY
from .ncr_aging_split import training_allowed
from .thermal_charge_diffusion import Circuit
from .dynamic_charge_observation import characterize,discharge,predict
from .sources import save,digest


def run(profile,cells,output,legacy_fit_plan=None,fit_spectrum=False,additive_age_transport=False,cutoff_weight=0.,fit_extension_plan=None,live_monitor=True):
    output.mkdir(parents=True,exist_ok=False)
    electrical=json.loads(profile.read_text())
    electrical['additive_age_transport']=additive_age_transport
    circuit=Circuit(output/'kernel')
    roles={r['physical_cell']:r['role'] for r in json.loads(POLICY.read_text())['files']}
    save(output/'plan.json',dict(electrical=str(profile),electrical_sha256=digest(profile),cells=cells,
        fit_extension_plan=str(fit_extension_plan) if fit_extension_plan else None,fit_extension_sha256=digest(fit_extension_plan) if fit_extension_plan else None,
        legacy_fit_plan=str(legacy_fit_plan) if legacy_fit_plan else None,first_repeat_only=True,
        final_opened=False,fit_spectrum=fit_spectrum,additive_age_transport=additive_age_transport,age_temperature_law=electrical.get('age_temperature_law','fresh-only'),cutoff_weight=cutoff_weight,scope='Conditional electrical observation; no aging coefficients fitted'))
    status=dict(kind='calendar_capacity',model='panasonic-ncr18650b',run=output.name,
        status='running',stage='Aged electrical observation with measured T(t); not a lifetime law',
        holdout='First repeats characterize transport; second repeats checked; final sealed',cases=[])
    save(output/'status.json',status)
    if live_monitor:
        live=Path('data/calibration/model-electrical-live/status.json');temporary=live.with_suffix('.new')
        temporary.unlink(missing_ok=True);temporary.symlink_to((output/'status.json').resolve());temporary.replace(live)
    reports=[]
    for cell in cells:
        if not training_allowed(cell,roles[cell],legacy_fit_plan,fit_extension_plan):raise ValueError('Excluded training cell')
        boundary_refusals=[]
        rows=load(cell,metadata_path=BASE/cell/'metadata.json',repeats=(0,1),boundary_refusals=boundary_refusals,temperature_history=True)
        initial=electrical['cells'][cell]
        seed=np.array([initial['capacity_ah'],np.log(initial['tau_25_s']),np.log(initial['r_25_ohm'])])
        if fit_spectrum:seed=np.r_[seed,np.log(electrical['slow_ratio'])]
        report=dict(cell=cell,targets=[],predictions=[],boundary_refusals=boundary_refusals,refusals=[],available_repeats=len(rows))
        tests=list(dict.fromkeys(r['test'] for r in rows))
        for number,test in enumerate(tests):
            pair=[r for r in rows if r['test']==test]
            first=next((r for r in pair if r['repeat']==0),None)
            if first is None:
                report['refusals'].append(dict(test=test,reason='No usable first-repeat characterization boundary'));continue
            try:
                if number==0:
                    target=dict(parameters=seed.tolist(),scope='Inherited five-temperature fresh fit; not refitted to aged data')
                else:
                    target=characterize(circuit,[first],electrical,capacity_upper=initial['capacity_ah'],seed=seed,fit_spectrum=fit_spectrum,cutoff_weight=cutoff_weight)
                    seed=np.array(target['parameters'])
                report['targets'].append(dict(test=test,day=first['day'],**target))
                for row in pair:
                    event=discharge(circuit,row,seed,electrical)
                    volts,bad,_=predict(circuit,row,seed,electrical)
                    error=volts-row['voltage']
                    report['predictions'].append(dict(test=test,repeat=row['repeat'],day=row['day'],capacity_ah=row['capacity_ah'],
                        predicted_capacity_ah=event['capacity_ah'],error_ah=event['capacity_ah']-row['capacity_ah'],event=event,
                        forced_voltage_domain_violation=float(max(abs(bad))),
                        loaded_voltage_rmse_v=float(np.sqrt(np.mean(error[row['loaded']]**2))),rest_voltage_rmse_v=float(np.sqrt(np.mean(error[row['rest']]**2)))))
            except ValueError as error:
                report['refusals'].append(dict(test=test,reason=str(error)))
            save(output/(cell+'.json'),report)
            curves=[]
            for repeat in (0,1):
                points=[r for r in report['predictions'] if r['repeat']==repeat]
                if not points:continue
                errors=np.array([r['error_ah'] for r in points])
                curves.append(dict(id=cell+f'/repeat{repeat}',split='conditional first-repeat fit' if repeat==0 else 'withheld second-repeat observation check',
                    days=[r['day'] for r in points],measured_capacity_ah=[r['capacity_ah'] for r in points],
                    predicted_capacity_ah=[r['predicted_capacity_ah'] for r in points],rmse_fraction=float(np.sqrt(np.mean(errors**2))/points[0]['capacity_ah'])))
            status['cases']=[c for c in status['cases'] if not c['id'].startswith(cell+'/')]+curves
            status['stage']=f'Aged electrical observation only; {cell}, reference {number+1}/{len(tests)}'
            save(output/'status.json',status)
        reports.append(report)
        for repeat in (0,1):
            error=np.array([r['error_ah'] for r in report['predictions'] if r['repeat']==repeat])
            report['first' if repeat==0 else 'second']=dict(points=len(error),rmse_ah=float(np.sqrt(np.mean(error**2))) if len(error) else None,
                max_abs_ah=float(max(abs(error))) if len(error) else None,within_0_1ah=int((abs(error)<=.1).sum()))
        save(output/'report.json',reports);save(output/(cell+'.json'),report)
        print(cell,report['second'],'refusals',len(report['refusals']),flush=True)
    status.update(status='complete; conditional observation assessment',stage='Aged electrical observation only; no lifetime calibration claimed')
    save(output/'status.json',status)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--cells',nargs='+',required=True);parser.add_argument('--legacy-fit-plan',type=Path)
    parser.add_argument('--fit-spectrum',action='store_true')
    parser.add_argument('--additive-age-transport',action='store_true')
    parser.add_argument('--cutoff-weight',type=float,default=0.)
    parser.add_argument('--fit-extension-plan',type=Path)
    parser.add_argument('--no-live',action='store_true')
    args=parser.parse_args();run(args.profile,args.cells,args.output,args.legacy_fit_plan,args.fit_spectrum,args.additive_age_transport,args.cutoff_weight,args.fit_extension_plan,not args.no_live)
