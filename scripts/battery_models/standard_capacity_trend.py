"""Diagnostic constant-boundary discharge of actual integrated aging states.

No measured capacities, spline fit, or altered aging forcing enter this curve.
Conditional predictions and their raw errors remain the calibration evidence.
"""
import numpy as np
from .dynamic_charge_observation import discharge


def sample_state(case, state, start, end, count=161):
    positions = np.unique(np.searchsorted(case['edges'], np.linspace(start, end, count)))
    if positions[-1] >= len(case['edges']):
        raise ValueError('Trend range outside integrated history')
    return positions, {key: value[positions].copy() for key, value in state.items()}


def curve(observer, parameters, case, positions, state):
    coordinates = observer.coordinates(parameters, case, state, positions, endpoint_state=True)
    # One fixed diagnostic protocol for every age and cell; never used as
    # experimental targets. Preserve the inherited OCV and charge reservoirs.
    row = dict(cell=case['cell'], initial_v=4.2, full_time=np.array([0., 1.]),
               full_current=np.array([-3.35, -3.35]), full_temperature=np.array([25., 25.]), duration_s=1.)
    events = [discharge(observer.circuit, row, x, observer.electrical) for x in coordinates]
    if any(not event['valid_domain'] for event in events):
        raise ValueError('Standard-condition trend violates finite charge stocks')
    return dict(trend_days=case['edges'][positions].tolist(),
                trend_capacity_ah=[event['capacity_ah'] for event in events],
                trend_label='Model at 25 C / 3.35 A / initial 4.2 V',
                trend_scope='Constant-condition diagnostic, not a fit to adjusted data. '
                            'Markers and residuals use each original measurement boundary.',
                conditional_markers=True)
