"""Compare logged current conventions against publisher Ah on fit HPPC inputs.

This checks acquisition semantics, not cell parameters. Final protocols are
never read, and voltage residuals do not select the current convention.
"""
import argparse
from pathlib import Path

import numpy as np

from .characterization import load, first_counter_segment
from .sources import digest, save
from .splits import Policy


def audit(source, split, model_id, output):
    policy = Policy(split, source, model_id)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for key, entry in sorted(policy.rows.items()):
        if entry['role'] != 'fit' or 'hppc' not in key.lower():
            continue
        path = source / key
        policy.allow_calibration_read(path)
        full = load(path)
        trace = first_counter_segment(full)
        dt, dq = np.diff(trace['time']), np.diff(trace['ah'])
        current = trace['current']
        errors = {}
        for rule, value in [('left', current[:-1]), ('right_hold', current[1:]),
                            ('linear', (current[:-1] + current[1:]) / 2)]:
            residual = dt * value / 3600 - dq
            errors[rule] = dict(increment_rmse_ah=float(np.sqrt(np.mean(residual**2))),
                                max_cumulative_ah=float(abs(np.cumsum(residual)).max()))
        rows.append(dict(path=str(path), sha256=digest(path), raw_rows=len(full['time']),
                         prefix_rows=len(current), cut_time_s=trace['counter_reset_cut_time_s'],
                         duration_s=float(trace['time'][-1] - trace['time'][0]),
                         current_rule_errors=errors))
    if not rows:
        raise ValueError('No verified fit HPPC inputs')
    save(output / 'report.json', dict(model_id=model_id, tests=rows,
        split_policy=str(split), split_sha256=digest(split), final_validation_opened=False,
        scope='Fit HPPC inputs only; reset-delimited prefixes. Source clock/counters unchanged. No voltage-score selection.'))
    (output / 'source.py').write_text(Path(__file__).read_text())
    print(f'{len(rows)} fit input histories audited', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('split', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--model-id', required=True)
    a = p.parse_args()
    audit(a.source, a.split, a.model_id, a.output)
