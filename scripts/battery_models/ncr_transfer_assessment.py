"""Combine frozen transfer results and preserved numerical-range retries."""
import argparse
import json
from pathlib import Path
import shutil

from .ncr_frozen_campaign import KNOWN, summary
from .sources import save, digest

CORE = ('diffusion_aging_model.py', 'diffusion_aging_observation.py',
        'maturation.py', 'maturation_kernel.cpp', 'charge_diffusion.py',
        'ncr_initial_characterization.py')


def run(campaign, retries, output):
    output.mkdir(parents=True, exist_ok=False)
    plan = json.loads((campaign/'plan.json').read_text())
    expected = {r['physical_cell'] for r in plan['cells']}
    selected, history = {}, {}
    core = {name: digest(campaign/'source'/name) for name in CORE}
    adapters = {}
    for run in [campaign, *retries]:
        if digest(run/'profile.json') != plan['profile_sha256']:
            raise ValueError('Cannot combine different model coefficients')
        if {name: digest(run/'source'/name) for name in CORE} != core:
            raise ValueError('Cannot combine different frozen model or initial-characterization code')
        adapters[str(run)] = {name:digest(run/'source'/name) for name in
            ('ncr18650b.py','state_aging_pair.py','ncr_frozen_campaign.py')}
        for row in json.loads((run/'report.json').read_text()):
            if row['cell'] not in expected:
                raise ValueError('Cell outside declared frozen screen')
            selected[row['cell']] = (row, run/row['cell'])
            history.setdefault(row['cell'], []).append(dict(run=str(run), outcome='evaluated'))
        for row in json.loads((run/'refusals.json').read_text()):
            history.setdefault(row['cell'], []).append(dict(run=str(run), outcome='refused', reason=row['reason']))
    if expected-set(history):
        raise ValueError('Not all declared cells have been processed')
    shutil.copyfile(campaign/'profile.json', output/'profile.json')
    reports, cases = [], []
    protocols = {}
    for cell,(row,folder) in sorted(selected.items(),key=lambda item:(item[1][0]['protocol'],item[0])):
        (output/cell).symlink_to(folder.resolve(), target_is_directory=True)
        reports.append(dict(row, result_path=str(folder/'report.json')))
        protocols.setdefault(row['protocol'], []).append(row)
        for repeat in (1,0):
            values = [p for p in row['predictions'] if p['repeat']==repeat]
            if not values:continue
            score=summary(values)
            cases.append(dict(id=f'{row["protocol"]}/{cell}/repeat{repeat+1}',
                split='prior r12 development' if cell in KNOWN else 'frozen transfer check',
                days=[p['day'] for p in values],measured_capacity_ah=[p['capacity_ah'] for p in values],
                predicted_capacity_ah=[p['predicted_capacity_ah'] for p in values],
                rmse_fraction=score['rmse_ah']/values[0]['capacity_ah']))
    protocol_scores={}
    for protocol, rows in sorted(protocols.items()):
        score=summary([p for row in rows for p in row['predictions'] if p['repeat']==1])
        score.update(cells=[r['cell'] for r in rows],conditions=rows[0]['condition'],
                     second_series_passing_cells=[r['cell'] for r in rows if r['second']['points'] and
                        r['second']['max_abs_ah']<=.1 and
                        not any(p['repeat']==1 for p in r['model_refusals']+r['input_refusals']) and
                        r['second']['non_voltage_events']==0 and r.get('numerical_solver_passed',False)],
                     pointwise_passing_cells=[r['cell'] for r in rows if r['second']['points'] and
                        r['second']['max_abs_ah']<=.1 and not r['model_refusals'] and not r['input_refusals'] and
                        r['second']['non_voltage_events']==0 and r.get('numerical_solver_passed',False)])
        protocol_scores[protocol]=score
    missing=sorted(expected-set(selected))
    result=dict(requested_cells=len(expected),evaluated_cells=len(reports),refused_cells=missing,
                unresolved={cell:history[cell][-1] for cell in missing},
                retries=history,protocols=protocol_scores,
                second_all=summary([p for r in reports for p in r['predictions'] if p['repeat']==1]),
                second_new=summary([p for r in reports if r['cell'] not in KNOWN for p in r['predictions'] if p['repeat']==1]),
                later_first=summary([p for r in reports for p in r['predictions'] if p['repeat']==0 and p['reference']>0]),
                observation_refusals={str(repeat+1):sum(p['repeat']==repeat for r in reports
                    for p in r['input_refusals']+r['model_refusals']) for repeat in (0,1)},
                scope='Frozen conditional development transfer; initial characterization only; final cells sealed',
                profile_sha256=plan['profile_sha256'],coefficients_changed=False,final_opened=False,
                core_sha256=core,adapter_sha256_by_run=adapters,
                numerical_scope='Tighter solver per evaluated cell; forcing grid refinement recorded separately')
    save(output/'report.json',reports);save(output/'summary.json',result)
    save(output/'plan.json',dict(campaign=str(campaign),retries=[str(r) for r in retries],
        profile_sha256=plan['profile_sha256'],cells=plan['cells']))
    second=result['second_new']
    save(output/'status.json',dict(kind='calendar_capacity',model='panasonic-ncr18650b',run=output.name,
        status='complete; frozen transfer screen',
        stage=f'{len(reports)}/{len(expected)} cells evaluated; new repeats {second["within_tolerance"]}/{second["points"]} within0.1Ah',
        holdout='Frozen r12; initial first-repeat characterization; final cells sealed',cases=cases))
    print(json.dumps({k:v for k,v in result.items() if k not in ('retries','protocols')},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--retries',type=Path,nargs='*',default=[])
    args=parser.parse_args();run(args.campaign,args.retries,args.output)
