"""Authorized, previously exposed capacity series and their retained seeds.

No final reserve is opened here. Source clocks remain publisher clocks;
normalizing a clock does not turn protocol counts into measured charge.
"""
import json
from pathlib import Path
import numpy as np
from .sources import digest


def read(path, evidence):
    path = Path(path)
    evidence[str(path)] = digest(path)
    return json.loads(path.read_text())


def summary_cases(name, evidence):
    run = 'data/calibration/' + name
    state = read(run + '/status.json', evidence)
    prior = read(run + '/frozen-candidate.json', evidence)
    cases = []
    for c in state['cases']:
        n = np.asarray(c['cycle_count'], float)
        cases.append(dict(id=c['id'], split=c['split'], time=n / 1000., dose=n / 1000.,
                          clock=n, capacity=np.asarray(c['measured_capacity_ah']),
                          baseline=np.asarray(c['predicted_capacity_ah'])))
    return cases, prior


def load(model):
    evidence = {}
    if model == 'lg-inr18650hg2':
        from hg2.model import load_cases
        from hg2.analytic_aging import predict as cycle
        from hg2.calendar_aging import predict as calendar
        path = Path('data/calibration/hg2-series-004/series.json')
        read(path, evidence)
        series, rows = load_cases(path)
        prior = read('examples/battery-models/lg-inr18650hg2-v1.json', evidence)
        wltp_path = Path(prior['aging']['wltp']['source'])
        wrapper = read(wltp_path, evidence)
        wltp = read(Path(wrapper['source_run']) / 'status.json', evidence)
        wltp = {c['id']: np.asarray(c['predicted']) for c in wltp['cases']}
        cases = []
        for c in rows:
            cfg = c['configuration']; kind = cfg['age_type']
            if kind == '1':
                baseline = calendar(prior['aging']['calendar']['coefficients'], c) * c['initial_capacity']
                dose = c['days'] / 100.
                feature = [float(cfg['age_temp']) / 15, float(cfg['age_soc']) / 40]
                unit = '100 physical days, includes scheduled checkups'
            else:
                dose = c['nominal_charges'] / 1000.
                if kind == '2':
                    component = 'warm_cycling' if float(cfg['age_temp']) >= 25 else 'cold'
                    baseline = cycle(prior['aging'][component]['coefficients'], c) * c['initial_capacity']
                    feature = [float(cfg['age_temp']) / 15, np.log(float(cfg['I_chg_max_cyc_A'])),
                               np.log(abs(float(cfg['I_dischg_max_cyc_A']))),
                               float(cfg['V_min_cyc_V']) / .749, float(cfg['V_max_cyc_V']) / .108]
                else:
                    baseline = wltp[c['id']]
                    feature = [float(cfg['age_temp']) / 15, float(cfg['age_profile'])]
                unit = '1000 measured positive nominal charges (3 Ah each)'
            group = kind + ':' + ','.join(f'{x:.9g}' for x in feature)
            cases.append(dict(id=c['id'], split=c['split'], time=c['days'], dose=dose,
                              clock=c['days'], capacity=c['capacity'], baseline=baseline,
                              group=group, family=kind, features=feature, configuration=cfg,
                              dose_unit=unit))
        scope = ('Nominal KIT regimes and interval-integrated exposure; measured initial capacity. '
                 'No within-cycle recovery, own-voltage cutoff or closed lifetime heat qualification. '
                 'Calendar clock includes scheduled checkups; do not add another calendar loss.')
        return cases, prior, evidence, scope, True
    if model == 'samsung-inr21700-30t':
        cases, prior = summary_cases('model-aging-samsung30t-20261119-r1', evidence)
        for c in cases:
            donor = c['id'] if c['split'] == 'fit' else 'BOOST CHARGING WITH NEGATIVE PULSES'
            c.update(group=donor, family='cycle', features=[], dose_unit='1000 published fast-charge/drive pairs')
        scope = prior['exposure'] + '; sparse capacity summaries identify irreversible limit only'
    elif model == 'kokam-slpb533459h4':
        cases, prior = summary_cases('model-aging-kokam-20261119-r1', evidence)
        for c in cases:
            c.update(group='Artemis40C', family='cycle', features=[], dose_unit='1000 published Artemis repetitions')
        scope = prior['exposure'] + '; common coefficients for all cells; irreversible limit only'
    elif model == 'a123-anr26650m1-b':
        prior = read('examples/battery-models/a123-anr26650m1-b-aging-v3.json', evidence)['parameters']
        obs = read(prior['source_observations'], evidence)
        identity = read(prior['identity_evidence'], evidence)['nominal_protocol_inputs']
        from .a123_capacity_refine import response
        cases = []
        for c in obs['cases']:
            if c['split'] != 'fit':
                raise ValueError('A123 final reserve may not be opened')
            n = np.asarray(c['wltp_repetitions'], float)
            current = identity['current_rms_a'][c['id']]
            q = n * identity['positive_charge_per_wltp_ah'][c['id']]
            baseline = response(prior['parameters'], q, current) * c['capacity_ah'][0]
            cases.append(dict(id=c['id'], split='fit', time=n / 1000, dose=q / 1000,
                              clock=n, capacity=np.asarray(c['capacity_ah']), baseline=baseline,
                              group=f'Irms={current:g}A', family='cycle', features=[current],
                              dose_unit='1000 nominal positive Ah, NOT measured full lifetime throughput'))
        scope = ('Two nominal WLTP schedules; full current history has gaps and ambiguous counters. '
                 'Separate input-regime coefficients cannot establish current scaling or recovery. '
                 '206k cell stays sealed; only irreversible limit identified.')
    else:
        raise ValueError('No aging series adapter for ' + model)
    return cases, prior, evidence, scope, False
