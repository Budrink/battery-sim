"""Sequential remaining-temperature calibration; whole final protocols stay sealed.

Each model keeps its own prior OCV, capacity and geometry. Source-Ah fits are
explicitly conditional candidates, never closed-SOC or native qualification.
"""
import argparse
import copy
import json
from pathlib import Path
import re
import traceback

import numpy as np

from . import characterization as char, e66, multi_rc, turnigy, temperature_impedance, temperature_spectrum
from .mcmaster_cc import read_csv_blocks
from .sources import digest, save
from .splits import Policy

JOBS = (
    ('turnigy-graphene-5000mah-65c', 'v2', ('-10 degC', '0 degC', '10 degC')),
    ('samsung-inr21700-30t', 'v2', ('-20degC', '-10degC', '0degC', '10degC')),
    ('lg-inr18650hg2', 'v4', ('n20degC', 'n10degC', '0degC', '10degC')),
    ('lg-e66', 'v3', ('-20degC', '-10degC', '0degC', '40degC')),
)

# One Python process can execute several model jobs. Preserve the sources
# loaded by that process, even if another terminal edits files between jobs.
SOURCE_NAMES=('electrical_campaign.py','multi_rc.py','characterization.py','polarization.py',
              'mcmaster_cc.py','turnigy.py','e66.py','splits.py','sources.py',
              'temperature_impedance.py','soc_polarization.py','temperature_spectrum.py')
LOADED_SOURCES={name:Path(__file__).with_name(name).read_bytes() for name in SOURCE_NAMES}


def load_prior(model, version):
    path = Path('examples/battery-models') / (model+'-electrical-'+version+'.json')
    wrapper = json.loads(path.read_text())
    if wrapper['model_id'] != model:
        raise ValueError('Wrong model seed')
    return path, wrapper.get('parameters', wrapper)


def row(name, trace, initial_i=0., elapsed=0., family='pulse'):
    t = trace['time']; i = trace['current']
    if len(t) < 4 or t[-1] <= t[0]:
        raise ValueError('Insufficient input trajectory')
    selected = np.r_[True, np.floor(t[1:]/5) != np.floor(t[:-1]/5)]
    selected |= np.r_[False, abs(np.diff(i)) > .2]
    check = (np.floor(t/300).astype(int) % 5) == 4
    if not np.any(selected & check):
        # Short cold cutoff tests may finish before the first 300 s check
        # block. Split by elapsed fraction instead, using the input clock only.
        check = np.minimum(4,np.floor(5*(t-t[0])/(t[-1]-t[0])).astype(int)) == 4
    if not np.any(selected & check) or not np.any(selected & ~check):
        raise ValueError('No separated training time blocks')
    return dict(id=name, trace=trace, initial_current_a=initial_i,
                initial_elapsed_s=elapsed, selected=selected, check=check, family=family)


def source_rows(model, profile, group):
    root = Path(profile['source'])
    policy = Policy(Path(profile['split_policy']['path']), root, model)
    manifest = json.loads((root/'source-manifest.json').read_text())
    entries = {r['path']: r for r in manifest['files']}
    seed = profile['temperature_groups'][group]
    rows = []; checks = []; excluded = []
    if model == 'lg-e66':
        folder = root/'extracted/Cell Data/Characterization'/group
        for suffix, family in (('_HPPC.mat', 'pulse'), ('_GITT.mat', 'pulse'), ('_Dis_0p5C.mat', 'cc')):
            p = e66.unique(folder.rglob('*'+suffix))
            rows.append(row(p.name, e66.read(p, policy), family=family))
        for p in sorted(folder.rglob('*_Cap_C_3.mat')):
            checks.append(row(p.name, e66.read(p, policy)))
    else:
        folder = root/'raw'/group
        pulse = Path(seed['sources'][1]); policy.allow_calibration_read(pulse)
        a = char.first_counter_segment(char.load(pulse)); a['current_interpolation'] = 'right_hold'
        rows.append(row(pulse.name, a))
        for p in sorted(folder.glob('*Dis_*.mat')):
            if policy.role(p) == 'final_validation':
                continue
            policy.allow_calibration_read(p)
            csvname = re.sub(r'_(?:n|-)?\d+degC_.*$', '', p.stem.split(' ', 1)[1])+'.csv'
            csvpath = p.with_name(csvname)
            expected = entries[str(csvpath.relative_to(root))]['metadata']['content_details']['sha256_hash']
            if digest(csvpath) != expected:
                raise ValueError('Changed original CSV '+str(csvpath))
            for a, first in read_csv_blocks(csvpath):
                b = turnigy.initial_boundary(first, a['current'][0], a['voltage'][0])
                a['ah'] = a['ah']-a['ah'][0]+b['charge_ah']
                a['current_interpolation'] = 'right_hold'
                rows.append(row(p.name+'#step'+a['step'], a, b['current_a'], b['elapsed_cc_s'], 'cc'))
        for p in sorted(folder.glob('*.mat')):
            if policy.role(p) != 'development_check' or not any(k in p.name for k in ('UDDS','HWFET','US06','Mixed','Cap_1C')):
                continue
            policy.allow_calibration_read(p)
            try:
                if model == turnigy.MODEL:
                    a = turnigy.read(p, policy); b = a['initial_boundary']
                else:
                    a = char.first_counter_segment(char.load(p))
                    b = dict(current_a=0., elapsed_cc_s=0.)
                a['current_interpolation'] = 'right_hold'
                checks.append(row(p.name, a, b['current_a'], b['elapsed_cc_s']))
            except ValueError as error:
                excluded.append(dict(path=str(p), sha256=digest(p), reason=str(error)))
    if not any(r['family'] == 'cc' for r in rows):
        raise ValueError('No complete CC training protocol')
    for r in rows:
        r['weight'] = .5/sum(other['family'] == r['family'] for other in rows)
    return rows, checks, excluded


def predict(model, r, baseline=False):
    a = r['trace']; i0 = r['initial_current_a']; elapsed = r['initial_elapsed_s']
    if model.get('electrical_model') == 'temperature_dependent_rc_spectrum':
        return temperature_spectrum.evaluate(model,a,i0,elapsed)
    if model.get('electrical_model') == 'measured_shell_temperature_fixed_capacitance':
        return temperature_impedance.evaluate(model,a,i0,elapsed)
    if 'rc_branches' in model:
        return multi_rc.evaluate(model, a, i0, elapsed)
    # Baseline retains its own logging convention; compare on identical rows.
    a = dict(a, current_interpolation=model.get('current_interpolation', 'linear') if baseline else 'right_hold')
    metrics, v = char.evaluate(model, a)
    v += model['r1_ohm']*i0*-np.expm1(-elapsed/model['tau_s'])*np.exp(-(a['time']-a['time'][0])/model['tau_s'])
    return metrics, v


def run(output, only=None, temperature=False, soc_dependence=False, prior_path=None, nonlinear=False, spectrum=False):
    output.mkdir(parents=True, exist_ok=False)
    jobs = [j for j in JOBS if only is None or j[0] == only]
    save(output/'plan.json', dict(jobs=jobs,
        objective='Remaining temperature groups, equal pulse/CC families; shared law per group',
        selection='300 s training blocks; if no check block, last fifth of input elapsed duration. Development never selects taus',
        tau_choices_s=multi_rc.TAU_CHOICES+[(30.,1000.),(100.,3000.)],
        final_reads=False, native_installed=False, measured_shell_temperature_input=temperature or spectrum,soc_dependent_r1=soc_dependence or spectrum,nonlinear_instantaneous_drop=nonlinear,
        temperature_rc_spectrum=spectrum, ocv_fixed_to_seed=spectrum,
        evidence_scope='Source-Ah conditional; original full input prefixes and original CSV DCH step clocks',
        screening=dict(development_mean_rms_v=.05, development_max_abs_v=.25,
                       note='Engineering development screen, not experimental uncertainty or independent qualification')))
    for name, content in LOADED_SOURCES.items():
        (output/name).write_bytes(content)
    status = dict(kind='electrical', run=output.name, status='running', cases=[],
                  stage='Remaining temperature campaign', holdout='Whole final protocols sealed',
                  assessment='Conditional development candidates; geometry and thermal parameters unchanged')
    save(output/'status.json', status)
    link = Path('data/calibration/model-electrical-live/status.json')
    temp = link.with_name('status.campaign.tmp')
    temp.unlink(missing_ok=True); temp.symlink_to((output/'status.json').resolve()); temp.replace(link)
    summary = {}; failed = []
    for model, version, groups in jobs:
        path, profile = load_prior(model, version)
        if prior_path is not None:
            path=prior_path;wrapper=json.loads(path.read_text());profile=wrapper.get('parameters',wrapper)
            if profile['model_id']!=model:raise ValueError('Mismatched retained candidate')
        candidate = copy.deepcopy(profile); changed = []
        for group in groups:
            key = model+'/'+group; directory = output/model/group
            directory.mkdir(parents=True)
            save(directory/'seed.json', dict(path=str(path), sha256=digest(path), parameters=profile['temperature_groups'][group]))
            status.update(model=model, stage='Fit '+key); save(output/'status.json', status)
            print('START', key, flush=True)
            try:
                rows, checks, excluded = source_rows(model, profile, group)
                save(directory/'excluded.json', excluded)
                training_ids = {id(r) for r in rows}
                save(directory/'sources.json', [dict(id=r['id'], role='training' if id(r) in training_ids else 'development',
                    source=r['trace'].get('source'), sha256=r['trace'].get('source_sha256'),
                    rows=len(r['trace']['time']), initial_current_a=r['initial_current_a'], initial_elapsed_s=r['initial_elapsed_s'],
                    counter_initial_ah=r['trace'].get('counter_initial_ah'), counter_reset_cut_time_s=r['trace'].get('counter_reset_cut_time_s'))
                    for r in rows+checks])
                seed = profile['temperature_groups'][group]
                fitted = (temperature_spectrum.solve(rows,seed) if spectrum else
                          temperature_impedance.solve(rows,seed,soc_dependence,nonlinear) if temperature else
                          multi_rc.solve(rows, seed, multi_rc.TAU_CHOICES+[(30.,1000.),(100.,3000.)]))
                save(directory/'parameters.json', fitted)
                report = []
                for is_training, collection in ((True, rows), (False, checks)):
                    for r in collection:
                        a=r['trace']; t=a['time']; metrics, v=predict(fitted,r)
                        _, old=predict(seed,r,True); e=v-a['voltage']; before=old-a['voltage']
                        metrics.update(id=r['id'],role='training' if is_training else 'development',
                            baseline_rmse_v=float(np.sqrt(np.mean(before**2))),
                            voltage_rmse_v=float(np.sqrt(np.mean(e**2))),voltage_max_abs_v=float(abs(e).max()),
                            time_rmse_v=float(np.sqrt(np.trapz(e**2,t)/(t[-1]-t[0]))))
                        report.append(metrics)
                        ids=np.unique(np.linspace(0,len(t)-1,min(1600,len(t))).astype(int))
                        status['cases'].append(dict(id=key+'/'+r['id'],split=metrics['role'],time_s=t[ids].tolist(),
                            measured_voltage_v=a['voltage'][ids].tolist(),predicted_voltage_v=v[ids].tolist(),
                            voltage_rmse_v=metrics['voltage_rmse_v']))
                save(directory/'report.json',report)
                dev=[r for r in report if r['role']=='development']
                result=dict(status='completed candidate',experiments=len(report),development_experiments=len(dev),
                    dev_mean_rms_v=float(np.mean([r['voltage_rmse_v'] for r in dev])) if dev else None,
                    dev_baseline_mean_rms_v=float(np.mean([r['baseline_rmse_v'] for r in dev])) if dev else None,
                    dev_max_abs_v=max((r['voltage_max_abs_v'] for r in dev),default=None),
                    rc_max_interval_residual_j=max(r['rc_max_interval_residual_j'] for r in report))
                result['development_screen_passed']=bool(dev and result['dev_mean_rms_v']<=.05 and result['dev_max_abs_v']<=.25)
                summary[key]=result;candidate['temperature_groups'][group]=fitted;changed.append(group)
                print(key, json.dumps(result),flush=True)
            except (ValueError, KeyError, FileNotFoundError) as error:
                failure=dict(group=key,error=str(error),traceback=traceback.format_exc())
                save(directory/'failure.json',failure);failed.append(failure)
                summary[key]=dict(status='blocked input or model fit',error=str(error))
                print('FAILED',key,str(error),flush=True)
            save(output/'summary.json',summary);save(output/'failures.json',failed)
            save(output/'status.json',status)
        candidate.update(retained_prior=str(path),retained_prior_sha256=digest(path),changed_temperature_groups=changed,
            qualification='candidate',native_installed=False,final_validation_opened=False,
            campaign=str(output),limits=profile.get('limits',[])+[
                'New groups: source-Ah conditional joint pulse/CC fit; independent closed-SOC validation pending.',
                'Cold capacity and OCV priors retained; no cell geometry, gas route, thermal or aging transfer.',
                'Whole final protocols excluded; current convention right_hold within changed groups only.',
                'Measured shell temperature conditions impedance; no autonomous thermal qualification.' if temperature or spectrum else
                'Frozen group temperature impedance; no within-test temperature response.'])
        save(output/model/'frozen-candidate.json',candidate)
    status.update(status='campaign complete; qualification remains per group',stage=f'{len(summary)} groups processed; {len(failed)} input/model failures')
    save(output/'status.json',status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path)
    p.add_argument('--model',choices=[j[0] for j in JOBS]);p.add_argument('--temperature',action='store_true')
    p.add_argument('--soc-dependence',action='store_true');p.add_argument('--prior',type=Path)
    p.add_argument('--nonlinear',action='store_true')
    p.add_argument('--spectrum',action='store_true')
    a=p.parse_args();run(a.output,a.model,a.temperature,a.soc_dependence,a.prior,a.nonlinear,a.spectrum)
