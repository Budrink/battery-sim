"""Frozen thermal-aging replay, tolerance refinement and comparison to r12."""
import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np

from .diffusion_aging_model import read_profile
from .ncr_thermal_inputs import load, BASE
from .thermal_maturation import Simulator, observe
from .sources import save, digest
from .ncr_charge_excursions import attach
from .ncr_aging_voltage import prepare as prepare_voltage, residual as voltage_residual


def replay(profile,inputs,cells,output,excursions=None,calendar_quadrature=None,pulse_exposure=None):
    output.mkdir(parents=True,exist_ok=False)
    frozen=json.loads(profile.read_text());p=np.asarray(frozen['parameters']);simulator=Simulator(output/'kernel',shared_calendar_feedback=frozen.get('shared_calendar_feedback',False),age_structured=frozen.get('age_structured'),thermal_recovery=frozen.get('thermal_recovery',False),initial_reference_boundary=frozen.get('initial_reference_boundary',False),recombination_complement=frozen.get('recombination_complement',False))
    if bool(frozen.get('pulse_exposure'))!=bool(pulse_exposure):raise ValueError('Pulse profile/forcing mismatch')
    observer=None
    if 'dynamic_electrical' in frozen:
        from .dynamic_aging_observation import Observation
        from .thermal_charge_diffusion import Circuit
        observer=Observation(Circuit(output/'electrical-kernel'),frozen['dynamic_electrical'],frozen.get('age_transport_law','exponential'),frozen.get('dynamic_voltage_boundary','forced-source'))
    shutil.copyfile(profile,output/'frozen-candidate.json')
    reports=[];curves=[];started=time.monotonic()
    status=dict(kind='calendar_capacity',model='panasonic-ncr18650b',run=output.name,status='running',stage='Frozen multi-regime replay',cases=[],holdout='Coefficients frozen; final cells sealed')
    save(output/'plan.json',dict(profile=str(profile),profile_sha256=digest(profile),inputs=str(inputs),cells=cells,pulse_exposure=str(pulse_exposure) if pulse_exposure else None,calendar_quadrature=str(calendar_quadrature) if calendar_quadrature else None,final_opened=False))
    for cell in cells:
        case=attach(load(inputs,cell),excursions,inputs) if excursions else load(inputs,cell)
        if calendar_quadrature:
            from .ncr_calendar_quadrature import attach as attach_calendar
            attach_calendar(case,calendar_quadrature,inputs)
        if pulse_exposure:
            from .ncr_pulse_exposure import attach as attach_pulse
            attach_pulse(case,pulse_exposure,inputs,frozen['dynamic_electrical'])
        if case['role']=='final_validation':raise ValueError('Sealed cell')
        if observer:observer.attach(case)
        state=simulator.history(p,case,frozen,tolerance=1e-10);pred=observe(p,case,frozen,state)
        tighter=simulator.history(p,case,frozen,tolerance=2e-11);check=observe(p,case,frozen,tighter)
        rows=case['observations']['rows'];actual=np.array([r['capacity_ah'] for r in rows]);error=pred['capacity_ah']-actual
        ledger=dict(persistent_monotone=bool(np.all(np.diff(state['persistent'])>=0)),minimum_stock=float(min(state['available'].min(),state['labile'].min())),stock_residual=float(np.max(abs(state['available']+state['persistent']+state['labile']-1))))
        if 'mature' in state:
            ledger.update(minimum_young=float(state['young'].min()),minimum_mature=float(state['mature'].min()),irreversible_monotone=bool(np.all(np.diff(state['persistent']+state['mature'])>=-1e-14)))
        if observer:
            voltage_audit=observer.audit_voltage(case,pred['parameters'])
        else:
            voltage_data=prepare_voltage(case);voltage_audit=voltage_residual(voltage_data,case,pred,frozen['common'])[1]
        evaluation_role='fit' if cell in frozen.get('fit_cells',[]) else case['role']
        report=dict(voltage=voltage_audit,cell=cell,protocol=case['protocol'],role=evaluation_role,publisher_role=case['role'],ledger=ledger,solver_refinement_max_ah=float(np.max(abs(pred['capacity_ah']-check['capacity_ah']))),predictions=[])
        if observer and observer.voltage_boundary!='forced-source':
            report['controlled_voltage']=observer.audit_controlled_voltage(case,pred['parameters'])
        for j,r in enumerate(rows):report['predictions'].append(dict(r,predicted_capacity_ah=float(pred['capacity_ah'][j]),error_ah=float(error[j]),day=float(case['edges'][pred['positions'][j]]),event=str(pred['event'][j]),persistent=float(state['persistent'][pred['positions'][j]]),labile=float(state['labile'][pred['positions'][j]])))
        if 'mature' in state:
            for j,row in enumerate(report['predictions']):
                row.update(young=float(state['young'][pred['positions'][j]]),mature=float(state['mature'][pred['positions'][j]]))
        for repeat in (0,1):
            mask=np.array([r['repeat']==repeat for r in rows]);e=error[mask]
            report['first' if repeat==0 else 'second']=dict(points=int(mask.sum()),rmse_ah=float(np.sqrt(np.mean(e*e))),max_abs_ah=float(max(abs(e))),within_tolerance=int(np.count_nonzero(abs(e)<=.1)))
            curves.append(dict(id=cell+'/'+case['protocol']+f'/repeat{repeat}',split='frozen '+case['role'],days=case['edges'][pred['positions'][mask]].tolist(),measured_capacity_ah=actual[mask].tolist(),predicted_capacity_ah=pred['capacity_ah'][mask].tolist(),rmse_fraction=float(np.sqrt(np.mean(e*e))/actual[mask][0])))
        report['r12_second']=json.loads((BASE/cell/'report.json').read_text())['second']
        reports.append(report);save(output/'report.json',reports)
        status.update(cases=curves,stage=f'Frozen replay {len(reports)}/{len(cells)}; {cell}',wall_s=time.monotonic()-started);save(output/'status.json',status)
        print(cell,report['second'],flush=True)
    summary={}
    for role in ('fit','development_check'):
        selected=[r for r in reports if r['role']==role];e=np.array([p['error_ah'] for r in selected for p in r['predictions'] if p['repeat']==1])
        if len(e):summary[role]=dict(cells=len(selected),points=len(e),within_tolerance=int((abs(e)<=.1).sum()),rmse_ah=float(np.sqrt(np.mean(e*e))),max_abs_ah=float(max(abs(e))))
    protocols={}
    for protocol in sorted({r['protocol'] for r in reports}):
        selected=[r for r in reports if r['protocol']==protocol]
        error=np.array([p['error_ah'] for r in selected for p in r['predictions'] if p['repeat']==1])
        protocols[protocol]=dict(cells=[r['cell'] for r in selected],points=len(error),rmse_ah=float(np.sqrt(np.mean(error**2))),max_abs_ah=float(max(abs(error))),within_tolerance=int((abs(error)<=.1).sum()))
    summary.update(protocols=protocols,evaluated_cells=len(reports),requested_cells=len(cells),title='Frozen thermal/calendar aging candidate',model_label='Frozen candidate')
    save(output/'summary.json',summary);status.update(status='complete; frozen candidate assessment');save(output/'status.json',status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--profile',type=Path,required=True);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--cells',nargs='+',required=True);p.add_argument('--excursions',type=Path);p.add_argument('--calendar-quadrature',type=Path);p.add_argument('--pulse-exposure',type=Path)
    a=p.parse_args();replay(a.profile,a.inputs,a.cells,a.output,a.excursions,a.calendar_quadrature,a.pulse_exposure)
