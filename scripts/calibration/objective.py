"""Burst-first scores. Censored prefixes never acquire invented event times."""
import numpy as np
from calibrate_fsri30_steel_vent import metrics, prune, shell
from calibrate_fsri30_heater_only import warmup_metrics


def targets(experiment):
    primary=experiment["time_s"][np.flatnonzero(experiment["T5_c"]>=400)[0]]
    secondary=experiment["time_s"][np.flatnonzero(
        (experiment["time_s"]>1900)&(experiment["T4_c"]>=400))[0]]
    return dict(primary_s=float(primary), secondary_s=float(secondary))


def first_crossing(times, temperatures, level):
    hits=np.flatnonzero(np.asarray(temperatures)>=level)
    if not len(hits) or hits[0]==0:
        return None
    i=hits[0]
    return float(times[i-1]+(times[i]-times[i-1])*
                 (level-temperatures[i-1])/(temperatures[i]-temperatures[i-1]))


def rise_duration(times, temperatures):
    """First 200 -> 600 C rise, interpolated; missing crossing is censored."""
    crossings=[first_crossing(times,temperatures,level) for level in (200.,600.)]
    return None if None in crossings else crossings[1]-crossings[0]


def primary_shape_constraints(m):
    """Observed failure bounds, independent of calm-slope cooling checks.

    Allow twice the experimental front or 10 s extra, whichever is larger.
    An unfinished front provides only a lower bound, never a passing gate.
    This is a search screening policy, not a physical material parameter.
    """
    result={}
    reference=m.get("experiment_rise_200_600_s")
    rise=m.get("primary_rise_200_600_s")
    bound=m.get("primary_rise_lower_bound_s")
    if reference is not None and reference>0:
        limit=max(2.*reference, reference+10.)
        if rise is not None:
            result["primary_front_too_wide"]=rise/limit-1.
        elif bound is not None and bound>limit:
            result["primary_front_too_wide"]=bound/limit-1.
    peak=m.get("primary_peak_s")
    reference_peak=m.get("experiment_primary_peak_s")
    if peak is not None and reference_peak is not None:
        result["primary_peak_more_than_100s_off"]=abs(peak-reference_peak)/100.-1.
    # A sharp initial front followed by a higher, late hump is not a pulse.
    # The observed maximum gives a lower bound: a future higher maximum can
    # only occur later. No descending side or invented future event is needed.
    delay=m.get("primary_peak_delay_lower_bound_s")
    reference_delay=m.get("experiment_primary_peak_delay_s")
    if delay is not None and reference_delay is not None:
        limit=max(2.*reference_delay,reference_delay+20.)
        if delay>limit:
            result["primary_peak_build_up_too_long"]=delay/limit-1.
    return result


def confirmed_peak(times, temperatures):
    """Observed primary-window maximum with a resolved descending side."""
    if len(times) < 3: return None
    i = int(np.argmax(temperatures))
    if i == 0 or times[-1]-times[i] < 20. or temperatures[i]-temperatures[-1] < 20.:
        return None
    return float(times[i])


def peak_delay_lower_bound(times, temperatures, first_400):
    if first_400 is None or not len(times) or max(temperatures)<600.:
        return None
    return max(0.,float(times[int(np.argmax(temperatures))])-first_400)


def primary_observation_pending(m):
    """Keep the burst prefix: 150 s minimum, resolved descent, 250 s cap.

    This delays empirical pruning only. Native numerical failures and ledgers
    remain enforced by the solver. Shape scores still retain observed faults.
    """
    start=m.get("first_400_s")
    if start is None:
        start=m.get("primary_start_200_s")
    if start is None:
        return False
    elapsed=m["last_s"]-start
    return elapsed<150. or (elapsed<250. and m.get("primary_peak_s") is None)


def observe(rows, experiment):
    if not rows:
        return {}
    m=metrics(rows,experiment)
    # Isolate the primary front from the later collective burst. This is a
    # shape diagnostic, not a demand to reproduce the thermocouple peak height.
    end=min(targets(experiment)["secondary_s"]-100.,
            (m.get("secondary_proxy_400_s") or float("inf"))-50.)
    primary=[r for r in rows if 1500.<=r["time_s"]<=end]
    mask=(experiment["time_s"]>=1500.)&(experiment["time_s"]<=end)
    m["primary_rise_200_600_s"]=rise_duration(
        [r["time_s"] for r in primary],[shell(r,"B10") for r in primary])
    m["experiment_rise_200_600_s"]=rise_duration(
        experiment["time_s"][mask],experiment["T5_c"][mask])
    start=first_crossing([r["time_s"] for r in primary],
                         [shell(r,"B10") for r in primary],200.)
    m["primary_start_200_s"]=start
    m["primary_rise_lower_bound_s"]=(primary[-1]["time_s"]-start
        if start is not None and m["primary_rise_200_600_s"] is None else None)
    m["primary_peak_s"]=confirmed_peak([r["time_s"] for r in primary],
                                       [shell(r,"B10") for r in primary])
    m["experiment_primary_peak_s"]=confirmed_peak(experiment["time_s"][mask],experiment["T5_c"][mask])
    m["primary_peak_delay_lower_bound_s"]=peak_delay_lower_bound(
        [r["time_s"] for r in primary],[shell(r,"B10") for r in primary],m.get("first_400_s"))
    reference_peak=m["experiment_primary_peak_s"]
    m["experiment_primary_peak_delay_s"]=(reference_peak-targets(experiment)["primary_s"]
        if reference_peak is not None else None)
    if rows:
        w=warmup_metrics(rows,experiment,600.)
        m.update(warmup_rmse_k=w["score_rmse_k"],warmup_bias_k=w["score_bias_k"],
                 warmup_max_abs_k=w["score_max_abs_k"])
    return m


def rejection(m, target):
    if primary_observation_pending(m):
        return None
    first=m.get("first_400_s")
    if first is not None and abs(first-target["primary_s"])>30.:
        return "primary_more_than_30s_off"
    for name,value in primary_shape_constraints(m).items():
        if value>0: return name
    reason=prune(m,target["primary_s"])
    if reason: return reason
    second=m.get("secondary_proxy_400_s")
    if second is not None and abs(second-target["secondary_s"])>100:
        return "secondary_more_than_100s_off"
    if m["last_s"]>target["secondary_s"]+100 and second is None:
        return "secondary_more_than_100s_late"
    return None


def evaluation(m, target, *, completed=False, until=3000., reason=None):
    """Positive constraint only for demonstrated failure, not an unobserved future."""
    if not m:
        return dict(trainable=False,complete=False,objective=None,constraint=None)
    violations={}; constraints={}
    vent=m.get("vent_onset_c")
    if vent is not None:
        constraints["vent"]=abs(vent-130.)/20-1.
    if vent is not None and abs(vent-130.)>20:
        violations["vent_temperature"]=(abs(vent-130.)-20)/20+1.
    elif m["last_s"]>=1500 and vent is None and m["T5_proxy_c"]>150:
        violations["missing_vent"]=1.+(m["T5_proxy_c"]-150)/30
        constraints["vent"]=violations["missing_vent"]
    for label,key,desired in (("primary","first_400_s",target["primary_s"]),
                              ("secondary","secondary_proxy_400_s",target["secondary_s"])):
        event=m.get(key)
        limit=30. if label=="primary" else 100.
        if event is not None: constraints[label]=abs(event-desired)/limit-1.
        if event is not None and abs(event-desired)>limit:
            violations[label+"_timing"]=abs(event-desired)/limit
        elif event is None and m["last_s"]>desired+100:
            # The time is right-censored. Temperature deficit is an observed
            # search hint; it is not an inferred time of an eventual explosion.
            deficit=max(0.,400-m["T5_proxy_c"])/200 if label=="primary" else 0.
            violations[label+"_not_observed"]=1.+deficit
            constraints[label]=violations[label+"_not_observed"]
    if m["last_s"]>=900 and m.get("warmup_max_abs_k") is not None:
        constraints["warmup"]=m["warmup_max_abs_k"]/30-1.
    # Fold shape into the primary gate: a fitted crossing time cannot rescue
    # a broad hump. Recompute this for historical runs as well as live trials.
    for name,value in primary_shape_constraints(m).items():
        constraints["primary"]=max(constraints.get("primary",-1.),value)
        if value>0: violations[name]=1.+value
    if reason == "warmup_divergence_30K":
        violations["temperature"]=1.+abs(m["T5_proxy_c"]-m["T5_exp_c"])/30
        constraints["warmup"]=violations["temperature"]
    if reason == "post1500_sustained_temperature_divergence":
        # A failed shoulder must never relabel an already fitted warm-up.
        limit=max(30., .05*(m["T5_exp_c"]+273.15))
        violations["postburst_temperature"]=abs(m["T5_proxy_c"]-m["T5_exp_c"])/limit
        constraints["thermal"]=violations["postburst_temperature"]
    full=completed and m["last_s"]>=until-1e-5
    if full and "thermal" not in constraints:
        constraints["thermal"]=-1.
    identified=all(m.get(k) is not None for k in
                   ("vent_onset_c","first_400_s","secondary_proxy_400_s"))
    if full and not identified:
        violations["missing_events"]=1.
    qualified=bool(full and identified and not violations)
    loss=None
    if qualified:
        # Timing dominates. Sharp peak amplitude is not a rejection criterion.
        loss=(abs(m["first_400_s"]-target["primary_s"])/10+
              abs(m["secondary_proxy_400_s"]-target["secondary_s"])/10+
              abs(vent-130.)/20+
              (m.get("warmup_rmse_k") or 0.)/10+
              .2*np.log1p((m.get("shoulder_rmse_k") or 0.)/50))
        if m.get("primary_rise_200_600_s") is not None and m.get("experiment_rise_200_600_s") is not None:
            loss+=3.*abs(m["primary_rise_200_600_s"]-m["experiment_rise_200_600_s"])/10.
        if m.get("primary_peak_s") is not None and m.get("experiment_primary_peak_s") is not None:
            loss+=abs(m["primary_peak_s"]-m["experiment_primary_peak_s"])/10.
    return dict(trainable=bool(violations or qualified), complete=bool(full),
                objective=float(loss) if loss is not None else None,
                constraint=float(sum(violations.values())) if violations or qualified else None,
                violations=violations, constraint_observations=constraints, burst_screen_passed=qualified,
                censored=not full, known_until_s=m["last_s"],
                vent_onset_c=vent, warmup_bias_k=m.get("warmup_bias_k"),
                primary_rise_200_600_s=m.get("primary_rise_200_600_s"),
                primary_rise_lower_bound_s=m.get("primary_rise_lower_bound_s"),
                experiment_rise_200_600_s=m.get("experiment_rise_200_600_s"),
                primary_peak_s=m.get("primary_peak_s"),
                primary_peak_delay_lower_bound_s=m.get("primary_peak_delay_lower_bound_s"),
                experiment_primary_peak_delay_s=m.get("experiment_primary_peak_delay_s"),
                experiment_primary_peak_s=m.get("experiment_primary_peak_s"),
                postburst_bias_k=(m["T5_proxy_c"]-m["T5_exp_c"]
                                 if reason=="post1500_sustained_temperature_divergence" else None),
                timing_errors_s={label: m[key]-target[label+"_s"]
                                 for label,key in (("primary","first_400_s"),
                                                   ("secondary","secondary_proxy_400_s"))
                                 if m.get(key) is not None},
                first_400_s=m.get("first_400_s"), secondary_proxy_400_s=m.get("secondary_proxy_400_s"))
