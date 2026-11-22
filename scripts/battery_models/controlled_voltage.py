"""CC-to-voltage-cutoff protocol followed by open-circuit rest.

The model controller turns off current at its own cutoff. Observations retain
their original timestamps; no curve or temperature rescaling is performed.
Measured T is a conditional boundary, not an autonomous thermal prediction.
"""
import numpy as np
from .dynamic_charge_observation import state_parameters, temperature_components, discharge
from .thermal_charge_diffusion import voltage


def predict(circuit,row,coordinates,electrical,event=None):
    parameters,resistance=state_parameters(row,coordinates,electrical)
    event=discharge(circuit,row,coordinates,electrical) if event is None else event
    if not event['valid_domain']:raise ValueError('Invalid own-cutoff state')
    stop=event['seconds']
    source_t=np.asarray(row['full_time']);source_i=np.asarray(row['full_current'])
    source_temp=np.asarray(row['full_temperature']);cc=source_t<=row['duration_s']
    tcc=source_t[cc];icc=source_i[cc];temperature_cc=source_temp[cc]
    # Match the existing own-cutoff extrapolation: continue requested CC and
    # hold its last measured temperature if the source has already stopped.
    future=np.arange(tcc[-1]+1.,stop+1.,1.)
    load=float(np.median(icc))
    command_t=np.r_[tcc,future]
    command_i=np.r_[icc,np.full(len(future),load)]
    command_temp=np.r_[temperature_cc,np.full(len(future),temperature_cc[-1])]
    grid=np.unique(np.r_[source_t,future[future<=stop],event.get('refinement_knots_s',[]),stop])
    # Integrating voltage needs more resolution than integrating charge:
    # OCV curvature immediately before cutoff and the3s RC rest response
    # otherwise depend on the placement of the source's sparse samples.
    # Add solver knots only; observation bins and source values stay fixed.
    near=np.r_[stop+np.arange(-300,301)*.1,grid[0]+np.arange(301)*.1]
    near=near[(near>grid[0])&(near<grid[-1])]
    grid=np.unique(np.r_[grid,near])
    switch=int(np.searchsorted(grid,stop))
    # The already supported h=0 boundary changes current without advancing
    # charge, diffusion modes or fast polarization. It is not a physical step.
    grid=np.insert(grid,switch+1,stop)
    current=np.interp(grid,command_t,command_i)
    temperature=np.interp(grid,command_t,command_temp)
    current[switch+1:]=0.
    temperature[switch+1:]=np.interp(grid[switch+1:],source_t,source_temp)
    method=circuit.three_volume if 'slow_ratio' in parameters else circuit.trajectory
    state=method(grid,current,temperature,**parameters)
    _,fresh=temperature_components(electrical,row['cell'])
    volts=voltage(state,current,temperature,electrical['common']['ocv_parameters'],
                  resistance,electrical['theta_r'],fresh_r_25=fresh)
    selected=np.searchsorted(grid,source_t[row['selected']],side='left')
    charge=float(-np.sum(np.diff(grid)*(current[1:]+current[:-1]))/7200)
    nodes=[state[key] for key in ('surface','bulk','deep') if key in state]
    minimum=float(min(x.min() for x in nodes));maximum=float(max(x.max() for x in nodes))
    if minimum < -1e-10 or maximum > 1+1e-10:
        raise ValueError('Controlled trajectory left finite charge domain')
    if abs(charge-event['capacity_ah'])>1e-8:
        raise ValueError('Controlled current/cutoff charge ledger mismatch')
    return dict(voltage=volts[selected],full_voltage=volts,event=event,time=grid,current=current,
                temperature=temperature,state=state,switch_index=switch,
                charge_ah=charge,charge_ledger_error_ah=charge-event['capacity_ah'],
                minimum_charge_fraction=minimum,maximum_charge_fraction=maximum,
                scope='Original observation clock; own cutoff then zero current; CC temperature held beyond observed cutoff, measured absolute-time temperature during model rest')


def linear_integral(time,values,points):
    """Primitive of a piecewise linear curve, including zero-duration jumps."""
    time=np.asarray(time);values=np.asarray(values);points=np.asarray(points)
    dt=np.diff(time)
    if np.any(dt<0) or points.min()<time[0] or points.max()>time[-1]:
        raise ValueError('Ordered integration grid and in-range points required')
    accumulated=np.r_[0.,np.cumsum(dt*(values[:-1]+values[1:])/2)]
    index=np.minimum(np.searchsorted(time,points,side='right')-1,len(time)-2)
    local=points-time[index]
    slope=np.divide(np.diff(values),dt,out=np.zeros_like(dt),where=dt>0)
    return accumulated[index]+values[index]*local+slope[index]*local**2/2


def observation_bins(row,minimum_interval_s=1.):
    selected=row['full_time'][row['selected']]
    candidates=np.r_[selected[0],(selected[1:]+selected[:-1])/2,selected[-1]]
    bounds=[candidates[0]]
    for value in candidates[1:-1]:
        if value-bounds[-1]>=minimum_interval_s:bounds.append(value)
    if len(bounds)>1 and candidates[-1]-bounds[-1]<minimum_interval_s:bounds.pop()
    bounds=np.r_[bounds,candidates[-1]]
    centers=(bounds[:-1]+bounds[1:])/2
    loaded=centers<=row['duration_s']
    return bounds,(loaded,~loaded)


def integrated_residual(row,replay,minimum_interval_s=1.,phase_overlap=False):
    """Compare fixed absolute-time bin means, not individual switch samples.

    Bins merge Voronoi intervals of existing samples to at least one second.
    Subsecond switch timing is not the target of this aging calibration. The
    measured and predicted curves are integrated on the same fixed clock.
    This makes a moving physical switch contribute continuously to the loss;
    no cutoff alignment, state smoothing, or source temperature scaling occurs.
    Raw instantaneous voltage errors remain available in the separate audit.
    """
    bounds,masks=observation_bins(row,minimum_interval_s)
    # The replay grid includes every source knot. Integrating the difference
    # avoids subtracting two large primitives when errors are millivolts.
    measured=np.interp(replay['time'],row['full_time'],row['full_voltage'])
    delta=replay['full_voltage']-measured
    if phase_overlap:
        # Capacity/own-cutoff residual scores the event mismatch separately.
        # Infer impedance from voltages only while both protocols request CC,
        # or both request rest. State/time trajectories are never realigned.
        stop=replay['event']['seconds'];end=bounds[-1]
        source_rest=row['full_time'][np.searchsorted(row['full_time'],row['duration_s'],side='right')]
        intervals=((bounds[0],min(stop,row['duration_s'],end)),
                   (min(max(stop,source_rest),end),end))
        integral=np.zeros(len(bounds)-1)
        for start,finish in intervals:
            lo=np.clip(bounds[:-1],start,finish);hi=np.clip(bounds[1:],start,finish)
            integral+=linear_integral(replay['time'],delta,hi)-linear_integral(replay['time'],delta,lo)
        error=integral/np.diff(bounds)
    else:
        difference=linear_integral(replay['time'],delta,bounds)
        error=np.diff(difference)/np.diff(bounds)
    return np.concatenate([error[mask]/np.sqrt(mask.sum()) for mask in masks if mask.any()])
