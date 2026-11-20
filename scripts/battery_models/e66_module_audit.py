"""Audit unsealed E66 module measurements before electrothermal fitting."""
import argparse
from pathlib import Path
import numpy as np

from .matlab_tables import read_tables
from .sources import digest, save
from .splits import Policy


SURFACE = ('A1', 'A2', 'A3', 'B1', 'C1', 'D1', 'E1', 'E2', 'E3')


def audit(data):
    """No sorting, filling, clock shifts, or silent removal of bad interior rows."""
    rows = len(data['RecordingTime'])
    finite = np.logical_and.reduce([np.isfinite(v) for v in data.values()])
    invalid = np.flatnonzero(~finite)
    end = int(invalid[0]) if len(invalid) else rows
    result = dict(original_rows=rows, first_invalid_row=end if end < rows else None,
                  all_rows_finite=bool(np.all(finite)), finite_prefix_rows=end,
                  finite_rows_after_first_invalid=int(finite[end:].sum()),
                  column_ranges={k: [float(np.nanmin(v)), float(np.nanmax(v))]
                                 for k, v in data.items()})
    if end < 2:
        return result
    d = {k: v[:end] for k, v in data.items()}
    t = d['RecordingTime']; dt = np.diff(t)
    result.update(time_start_s=float(t[0]), time_end_s=float(t[-1]),
                  backwards_steps=int((dt < 0).sum()), duplicate_times=int((dt == 0).sum()),
                  max_gap_s=float(dt.max()), median_gap_s=float(np.median(dt)),
                  cell_ids=np.unique(d['CellID']).tolist(),
                  surface_excursion_c={k: float(np.ptp(d[k])) for k in SURFACE},
                  surface_spread_max_c=float(np.ptp(np.array([d[k] for k in SURFACE]), axis=0).max()),
                  bms_avl_current_opposite_sign_rmse_a=float(np.sqrt(np.mean((d['BMS_Current']+d['AVL_Current'])**2))),
                  bms_avl_current_same_sign_rmse_a=float(np.sqrt(np.mean((d['BMS_Current']-d['AVL_Current'])**2))))
    if np.any(dt < 0):
        result['input_qualified'] = False
        return result
    current = d['AVL_Current']
    methods = dict(left_hold=current[:-1], right_hold=current[1:],
                   linear=(current[:-1]+current[1:])/2)
    counters = {}
    for mode, interval in methods.items():
        pred = np.r_[0., np.cumsum(interval*dt/3600)]
        measured = d['AhAccu_Charge']+d['AhAccu_Discharge']
        error = pred-(measured-measured[0])
        counters[mode] = dict(closure_ah=float(error[-1]), max_abs_ah=float(np.abs(error).max()),
                             increment_rmse_ah=float(np.sqrt(np.mean(np.diff(error)**2))))
    result['net_counter_checks'] = counters
    result['input_qualified'] = False
    result['qualification_note'] = 'Source diagnostics only; interval/sign/counter semantics need qualification before thermal fit'
    return result


def run(source, split, output):
    policy = Policy(split, source, 'lg-e66')
    output.mkdir(parents=True, exist_ok=False)
    for name in ('matlab_tables.py', 'e66_module_audit.py', 'splits.py'):
        (output/name).write_text(Path(__file__).with_name(name).read_text())
    results = []
    for row in policy.document['files']:
        if '/Module Data/' not in row['path'] or row['role'] == 'final_validation':
            continue
        path = source/row['path']
        policy.allow_calibration_read(path)
        data, schema = read_tables(path)
        metrics = audit(data)
        results.append(dict(path=str(path), sha256=digest(path), role=row['role'],
                            schema=schema, metrics=metrics))
        print(path.name, metrics['finite_prefix_rows'], metrics.get('max_gap_s'),
              metrics.get('net_counter_checks'), flush=True)
        save(output/'report.json', dict(model_id='lg-e66', numerical_adapter_only=True,
             final_module_files_opened=False, decoder_sha256=digest(Path(__file__).with_name('matlab_tables.py')),
             split_sha256=digest(split), experiments=results))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'split', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.source, args.split, args.output)
