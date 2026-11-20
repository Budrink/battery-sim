"""Consolidate completed, frozen HG2 lifetime checks, including unmasked errors."""
import argparse
import json
from pathlib import Path

import numpy as np

from .sources import digest, save


def summarize(output):
    inputs=[];reports={};curves=[];profile_hashes=None
    for number in (1,2,3):
        run=Path(f'data/calibration/model-hg2-lifetime-feedback-20261119-r{number}')
        audit=Path(f'data/development/hg2-lifetime-boundary-20261119-r{number}/report.json')
        source=json.loads((run/'source.json').read_text())
        state=json.loads((run/'status.json').read_text())
        if state['status']!='lifetime coupling diagnostic complete':
            raise ValueError('Lifetime run is not complete')
        if source['soc_mode']!='publisher' or source['parameters_refitted'] or source['final_validation_opened']:
            raise ValueError('Incompatible source scope')
        if profile_hashes is None:profile_hashes=source['profiles']
        if source['profiles']!=profile_hashes:raise ValueError('Different frozen component versions')
        rows=json.loads((run/'report.json').read_text());phase=json.loads(audit.read_text())
        if phase['source_report_sha256']!=digest(run/'report.json'):
            raise ValueError('Phase audit belongs to a different report')
        if set(rows)!=set(source['cells']):raise ValueError('Missing lifetime cells')
        inputs.append(dict(run=str(run),report_sha256=digest(run/'report.json'),audit=str(audit),audit_sha256=digest(audit)))
        for cid,row in rows.items():
            if cid in reports:raise ValueError('Duplicate physical cell')
            if set(row['runs'])!={'forecast-aging','fresh-R0-control'}:raise ValueError('Incomplete paired controls')
            result={k:v for k,v in row.items() if k not in ('runs','capacity_checks')};result['runs']={}
            for tag,scores in row['runs'].items():
                with np.load(run/(cid+'-'+tag+'.npz')) as a:
                    error=a['sensor_k']-a['measured_k']
                    actual_rise=a['measured_k']-a['bath_k']
                    full=dict(rmse_k=float(np.sqrt(np.mean(error**2))),max_abs_k=float(np.max(abs(error))),
                              bias_k=float(np.mean(error)),rows=len(error),
                              measured_rise_over_bath_p95_k=float(np.percentile(actual_rise,95)))
                ledger=scores['ledgers']
                residual=(ledger['ohmic_heat_j']+ledger['polarization_heat_j']+ledger['reversible_heat_j']-
                          ledger['boundary_out_j']-ledger['stored_change_j'])
                result['runs'][tag]=dict(unmasked_all_rows=full,
                    original_boundary_qualified_scores=scores,
                    regular_operation={k:v for k,v in phase['cases'][cid][tag].items() if k.startswith('regular_')},
                    global_thermal_residual_j=residual)
            reports[cid]=result
        curves.extend(state['cases'])
    if len(reports)!=9:raise ValueError('Expected all nine intended physical histories')
    output.mkdir(parents=True,exist_ok=False)
    (output/'source.py').write_text(Path(__file__).read_text())
    save(output/'report.json',dict(model_id='lg-inr18650hg2',physical_cells=9,paired_runs=18,cases=reports,
        sources=inputs,component_hashes=profile_hashes,parameters_refitted=False,final_validation_opened=False,
        qualification='development only; publisher SOC conditioned, not a closed SOC prediction',
        thermal_tolerance='User accepts 1–2 C for20–100 C rises; not automatically an acceptance gate for weak few-degree excitation',
        scoring='Unmasked all-row results retained beside original scores excluding first hour/uncertain bath and metadata-defined regular-operation audit'))
    save(output/'status.json',dict(kind='thermal',model='HG2 cylindrical contents + steel shell',run=output.name,
        status='nine-cell lifetime checks complete',stage='Frozen electrical / thermal / aging composition; paired controls',
        assessment='No refit. Publisher SOC conditioning; independent final cells remain sealed.',
        holdout='Development histories; no final lifetime qualification',parameters={},cases=curves))
    print(json.dumps({cid:{tag:dict(rmse_k=v['unmasked_all_rows']['rmse_k'],
        regular_rmse_k=v['regular_operation']['regular_shell_rmse_k'],global_thermal_residual_j=v['global_thermal_residual_j'])
        for tag,v in row['runs'].items()} for cid,row in reports.items()},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    args=parser.parse_args();summarize(args.output)
