"""Refine measured forcing before aggregation, without changing its integrals.

Thresholds are numerical resolution controls, not fitted material parameters.
The finest available input grid is an explicit floor, never fabricated detail.
"""
import numpy as np


def accumulate_variation(edges, times, signals, thresholds):
    """Total measured variation per finest interval, including short pulses."""
    edges, times, signals, thresholds = map(np.asarray, (edges, times, signals, thresholds))
    if (edges.ndim != 1 or len(edges) < 2 or np.any(np.diff(edges) <= 0)
            or times.ndim != 1 or np.any(np.diff(times) <= 0)
            or signals.shape != (len(times), len(thresholds))
            or thresholds.ndim != 1 or np.any(thresholds <= 0)
            or not all(np.isfinite(x).all() for x in (edges, times, signals, thresholds))):
        raise ValueError('Invalid adaptive forcing samples or thresholds')
    # Assign an edge transition to its left interval; its two surrounding
    # finest edges will be retained if a change exceeds the budget.
    row = np.searchsorted(edges, times[1:], side='left') - 1
    valid = (row >= 0) & (row < len(edges)-1)
    changes = np.abs(np.diff(signals, axis=0)) / thresholds
    return np.stack([np.bincount(row[valid], weights=changes[valid, k],
                                minlength=len(edges)-1) for k in range(len(thresholds))], axis=1)


def refine_edges(keep, variation):
    """Retain coarse boundaries and split when any cumulative variation > 1.

    A finest interval already exceeding the budget is retained whole and
    explicitly counted as unresolved; its missing chronology is not invented.
    """
    keep = np.asarray(keep, dtype=bool).copy()
    variation = np.asarray(variation, dtype=float)
    if (variation.ndim != 2 or len(keep) != len(variation)+1
            or not np.isfinite(variation).all() or np.any(variation < 0)):
        raise ValueError('Invalid forcing variation')
    keep[0] = keep[-1] = True
    budget = np.zeros(variation.shape[1])
    for i, change in enumerate(variation):
        if keep[i]:
            budget[:] = 0
        if np.any(budget + change > 1):
            keep[i] = True
            budget[:] = 0
        budget += change
        if np.any(change > 1):
            keep[i+1] = True
    return keep, dict(unresolved_finest_intervals=int(np.count_nonzero(np.any(variation > 1, axis=1))),
                     maximum_finest_variation=float(variation.max(initial=0)))


def preserve_boundary(keep, edges, time):
    """Bracket a measured protocol boundary at available input resolution."""
    i = int(np.searchsorted(edges, time))
    if i < len(edges):
        keep[i] = True
    if i > 0:
        keep[i-1] = True


def measured_edges(edges, keep, metadata, thresholds):
    """Stream one raw test at a time; no capacity observations enter selection."""
    import h5py
    variation = np.zeros((len(edges)-1, 3))
    keep = keep.copy()
    origin = metadata['references'][0]['absolute_day']
    with h5py.File(metadata['source']) as source:
        for record in sorted(source['info'][:], key=lambda r: (float(r['startdatetime']), int(r['idtest']))):
            group = source['tests'][f"test_{int(record['idtest']):04}"]
            time = float(record['startdatetime'])-origin+group['test_time'][:].astype(float)/86400
            if time[0] > edges[-1]:
                break
            valid = np.r_[True, np.diff(np.maximum.accumulate(time)) > 0]
            time = time[valid]
            temperature = group['temperature'][:].astype(float)[valid]
            missing = (temperature <= -273.15) | ~np.isfinite(temperature)
            if missing.any():
                nominal = metadata['condition'].get('temperature_c')
                if nominal is None:
                    raise ValueError('Missing temperature boundary')
                temperature[missing] = nominal
            signals = np.column_stack((group['current'][:][valid],
                                       group['voltage'][:][valid], temperature))
            variation += accumulate_variation(edges, time, signals, thresholds)
            preserve_boundary(keep, edges, time[0])
            preserve_boundary(keep, edges, time[-1])
    selected, report = refine_edges(keep, variation)
    report.update(threshold_current_a=float(thresholds[0]), threshold_voltage_v=float(thresholds[1]),
                  threshold_temperature_k=float(thresholds[2]),
                  finest_intervals=len(edges)-1, selected_intervals=int(selected.sum()-1),
                  scope='Raw I/V/T total variation before integral aggregation; finest-grid floor explicit')
    return selected, report
