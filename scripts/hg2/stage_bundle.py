"""Collect completed HG2 stages without merging empirical laws into native physics."""
import argparse
import json
from pathlib import Path
from .calibrate import atomic_json
from .thermal_series import digest
from .stage_io import publish,state


def bundle(root,profile_output):
    definitions=[('resistance','01-resistance','hg2-kit-v2-empirical-resistance-aging'),
                 ('calendar','02-calendar','hg2-kit-v2-empirical-calendar-aging'),
                 ('cold','03b-cold-only','hg2-kit-v2-empirical-cold-cycling'),
                 ('wltp','04-wltp','hg2-kit-v2-conditional-wltp-aging')]
    records={};summary={};parameters={}
    # External warm candidate is deliberately retained after the joint extension regressed it.
    warm=Path('data/calibration/hg2-lifetime-aging-20261119-r7')
    cases={}
    for tag,folder,scope in definitions:
        run=root/folder;model=json.loads((run/'frozen-candidate.json').read_text())
        report=json.loads((run/'report.json').read_text());status=json.loads((run/'status.json').read_text())
        if tag=='resistance':summary[tag]={k:v['all']['aggregate'] for k,v in report['scores'].items()}
        else:summary[tag]=report['cold']['aggregate'] if tag=='cold' else report['aggregate']
        for c in status['cases']:
            if tag=='resistance':continue
            if tag=='cold' and float(c['configuration']['age_temp'])>=25:continue
            if c['id'] in cases:raise ValueError('Overlapping capacity domains')
            cases[c['id']]=c
        target=profile_output/f'hg2-kit-{tag}-candidate-20261119-all-r1.json'
        if target.exists():raise FileExistsError(target)
        profile=dict(parameters=model,status='candidate, not native promotion',source_run=str(run),
            report_sha256=digest(run/'report.json'),scores=summary[tag],
            retained_thermal_profile='examples/calibration/hg2-kit-cycle-heat-candidate-20261119-r3.json',
            development_check_only=True)
        atomic_json(target,profile);parameters[tag]=str(target)
        # Empirical fixture-specific response: no microscopic or high-T interpretation.
        from model_evidence import record
        records[tag]=record('constitutive_law',scope,profile,
            dict(report=str(run/'report.json'),report_sha256=digest(run/'report.json'),
                 native_law_installed=False,full_warmup_validation=False,development_checks_only=True),
            compatibility=dict(cell='LG INR18650HG2',source='KIT-v2',fixture='KIT documented thermal baths',
                               stage=tag,model_class='conditional empirical response, not native R1'),
            qualification='candidate',producer_core='hg2-python-identification-v1',activate_development=True)
    for c in json.loads((warm/'status.json').read_text())['cases']:
        if c['id'] in cases:raise ValueError('Warm candidate overwritten')
        cases[c['id']]=c
    rrows=json.loads((root/'01-resistance'/'status.json').read_text())['cases']
    for row in rrows:
        c=cases[row['id']]
        for key in ('pulse_days','measured_mohm','predicted_mohm','measured_1s_mohm','resistance_rmse_mohm'):c[key]=row[key]
    if len(cases)!=227:raise ValueError(f'Expected 227 usable cells, got {len(cases)}')
    st=state(root,'4/4 All stages evaluated','Capacity: retained warm + separate calendar/cold/WLTP candidates. Resistance conditioned on previous measured capacity, not an end-to-end forecast.')
    st.update(status='first-pass series complete; development candidates',cases=[cases[k] for k in sorted(cases)],
              parameters=parameters,evaluations=4,assessment='227 cells; one excluded for absent control discharges. No native thermal/chemistry changes.')
    publish(root,st)
    atomic_json(root/'stage-summary.json',dict(scores=summary,profiles=parameters,registry=records,
        warm_retained='examples/calibration/hg2-kit-analytic-aging-candidate-20261119-r7.json',
        excluded='P065_2_S03_C02: no control discharge observations',calibration_complete=False,
        note='Finished first-pass screens, not a universal coupled/native aging calibration'))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    p.add_argument('--profiles',type=Path,default=Path('examples/calibration'));a=p.parse_args();bundle(a.root,a.profiles)
