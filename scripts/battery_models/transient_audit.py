"""Localize electrical residuals without fitting or opening final protocols.

Input-only partitions retain every row. These diagnostics do not replace the
whole-trajectory scores and do not establish an acquisition timing defect.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .characterization import evaluate, first_counter_segment, load
from .sources import digest, save
from .splits import Policy


def partitions(time, current, soc):
    jumps = np.r_[False, abs(np.diff(current)) > 5.]
    last = np.maximum.accumulate(np.where(jumps, time, -np.inf))
    age = time-last
    temporal = dict(switch_row=jumps, within_1s=(~jumps)&(age <= 1.),
                    after_1_to_10s=(age > 1.)&(age <= 10.),
                    after_10s_or_no_switch=age > 10.)
    charge = dict(below_10pct=soc < .1, middle=(soc >= .1)&(soc <= .9),
                  above_90pct=soc > .9)
    return temporal, charge, age


def summary(error, mask):
    values = error[mask]
    return dict(rows=int(mask.sum()), rmse_v=float(np.sqrt(np.mean(values**2))) if len(values) else None,
                max_abs_v=float(abs(values).max()) if len(values) else None,
                squared_error_sum_v2=float(values@values), over_250mv_rows=int((abs(values) > .25).sum()))


def run(profile_path, output):
    wrapper = json.loads(profile_path.read_text()); profile = wrapper['parameters']
    policy = Policy(Path(profile['split_policy']['path']), Path(profile['source']), wrapper['model_id'])
    output.mkdir(parents=True, exist_ok=False)
    plan = dict(profile=str(profile_path), profile_sha256=digest(profile_path),
                split_sha256=digest(policy.path), selection='Previously scored warm drive development checks only',
                switch_threshold_a=5., temporal_edges_s=[1., 10.], soc_edges=[.1, .9],
                full_scores_retained=True, fit=False, final_read=False)
    save(output/'plan.json', plan)
    for name in ('transient_audit.py', 'characterization.py', 'sources.py', 'splits.py'):
        (output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    results = []
    for group, selection in profile['warm_selection'].items():
        report_path = Path(selection['run'])/'report.json'
        if digest(report_path) != selection['report_sha256']:
            raise ValueError('Prior report changed')
        report = json.loads(report_path.read_text())[group]
        model = profile['temperature_groups'][group]
        for name, previous in report.items():
            if previous['split'] != 'frozen development check':
                continue
            path = policy.source/'raw'/group/name
            policy.allow_calibration_read(path)
            a = first_counter_segment(load(path))
            a['current_interpolation'] = model['current_interpolation']
            metrics, predicted = evaluate(model, a)
            error = predicted-a['voltage']; t = a['time']; current = a['current']
            soc = 1+a['ah']/model['c20_discharge_capacity_ah']
            temporal, charge, age = partitions(t, current, soc)
            worst = int(np.argmax(abs(error)))
            neighborhood = slice(max(0, worst-5), min(len(t), worst+6))
            result = dict(group=group, source=str(path), source_sha256=digest(path), metrics=metrics,
                          all_rows=summary(error, np.ones(len(t), dtype=bool)),
                          temporal={k: summary(error, v) for k, v in temporal.items()},
                          soc={k: summary(error, v) for k, v in charge.items()},
                          worst=dict(time_s=float(t[worst]), soc=float(soc[worst]),
                                     since_jump_s=float(age[worst]) if np.isfinite(age[worst]) else None),
                          neighborhood=dict(time_s=t[neighborhood].tolist(), current_a=current[neighborhood].tolist(),
                                            measured_v=a['voltage'][neighborhood].tolist(), predicted_v=predicted[neighborhood].tolist()))
            results.append(result)
            save(output/'report.json', dict(plan=plan, cases=results, complete=False))
            print(group, name, 'max mV', round(metrics['voltage_max_abs_v']*1000, 1), result['worst'], flush=True)
    if digest(profile_path) != plan['profile_sha256']:
        raise ValueError('Profile changed during audit')
    save(output/'report.json', dict(plan=plan, cases=results, complete=True, parameters_unchanged=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', type=Path); parser.add_argument('output', type=Path)
    args = parser.parse_args(); run(args.profile, args.output)
