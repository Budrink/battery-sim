"""Multi-anchor Bayesian refinement using all compatible observed prefixes.

The candidate pool is cheap surrogate evaluation, not a grid of simulations.
Missing events never become fabricated timestamps or successful constraints.
"""
import math
import numpy as np
from scipy.special import ndtr
from scipy.stats import qmc
from bounded_bayes import GaussianProcess, expected_improvement
from .model import SPACE, in_region
from .refinement import STAGES, constraints, select_anchor


def anchor_rank(row):
    """Observed passing prefix first; cooling cannot rescue a missed cascade."""
    values = constraints(row)
    depth = 0
    for gate in STAGES:
        if gate not in values or values[gate] > 0:
            break
        depth += 1
    next_gate = STAGES[min(depth, len(STAGES)-1)]
    return (-depth, values.get(next_gate, math.inf),
            sum(abs(v) for v in row.get("timing_errors_s", {}).values()))


def select_anchors(observations, bounds, count=4):
    """Retain several good, distinct parameter sets, not one fixed slice."""
    lower, upper = bounds
    width = np.maximum(upper-lower, 1e-12)
    ranked = sorted((r for r in observations if in_region(r["x"], bounds)),
                    key=anchor_rank)
    chosen = []
    for row in ranked:
        if all(np.linalg.norm((np.asarray(row["x"])-r["x"])/width) > .02
               for r in chosen):
            chosen.append(row)
        if len(chosen) == count:
            break
    return chosen


def shoulder_prefix_loss(row):
    """Measured prefix merit, NOT a full-trajectory objective or validation.

    Timing and front errors use a 10 s scale. The thermal constraint adds a
    shoulder penalty only after both events and the front have been observed.
    Primary 30 s / secondary 100 s timing limits remain screening rules.
    """
    times = row.get("timing_errors_s", {})
    rise = row.get("primary_rise_200_600_s")
    reference = row.get("experiment_rise_200_600_s")
    thermal = constraints(row).get("thermal")
    if (any(times.get(g) is None for g in ("primary", "secondary")) or
            rise is None or reference is None or thermal is None):
        return None
    return math.log1p(sum((times[g]/10.)**2 for g in ("primary", "secondary")) +
                      ((rise-reference)/10.)**2 + max(0., thermal)**2)


def propose_multistart(observations, *, seed, pool_size=4096, bounds=None):
    bounds = bounds if bounds is not None else (np.zeros(len(SPACE)), np.ones(len(SPACE)))
    lower, upper = map(np.asarray, bounds)
    observations = [r for r in observations if in_region(r["x"], bounds)]
    anchors = select_anchors(observations, bounds)
    if not anchors:
        raise ValueError("Multi-start GP needs compatible observed runs inside the search region")
    stage, _ = select_anchor(observations)
    width = np.maximum(upper-lower, 1e-12)
    used = np.asarray([r["x"] for r in observations])
    scale = lambda x: (np.asarray(x)-lower)/width
    u = qmc.Sobol(len(SPACE), scramble=True,
                  seed=(seed+104729*len(observations)) % (2**32)).random_base2(
                      int(math.ceil(math.log2(pool_size))))
    # Both tight and wider neighborhoods of EVERY anchor; all coordinates may
    # move jointly. No per-coordinate sensitivity queue or minimum-sample reset.
    owners = np.arange(len(u)) % len(anchors)
    radius = np.where((np.arange(len(u))//len(anchors)) % 2 == 0, .05, .18)
    centers = np.asarray([anchors[i]["x"] for i in owners])
    lo = np.maximum(lower, centers-radius[:, None]*width)
    hi = np.minimum(upper, centers+radius[:, None]*width)
    pool = lo+(hi-lo)*u
    distance = np.min(np.linalg.norm(scale(pool)[:, None, :]-scale(used)[None, :, :], axis=2), axis=1)
    keep = distance > 1e-4
    pool, distance, owners, radius = pool[keep], distance[keep], owners[keep], radius[keep]
    if not len(pool):
        raise ValueError("No distinct multi-start candidate inside the search region")
    predictions = {}
    log_probability = np.zeros(len(pool))
    for gate in STAGES[:STAGES.index(stage)]:
        known = [r for r in observations if gate in constraints(r)]
        if not known:
            continue
        mean, sd = GaussianProcess(scale([r["x"] for r in known]),
                                   [constraints(r)[gate] for r in known]).predict(scale(pool))
        sd = np.sqrt(sd*sd+.05**2)
        log_probability += np.log(np.clip(ndtr(-mean/sd), 1e-12, 1.))
        predictions[gate] = (mean, sd, len(known))
    complete = [r for r in observations if r.get("complete") and r.get("constraint") == 0
                and r.get("objective") is not None]
    # Do not trade an already fitted onset for a better broad-hump score.
    # Fit timing separately: the combined primary constraint can be dominated
    # by width, hiding a drift of ignition time from the acquisition function.
    onset=[r for r in observations if r.get("timing_errors_s",{}).get("primary") is not None]
    if onset and STAGES.index(stage)>=STAGES.index("primary"):
        mean,sd=GaussianProcess(scale([r["x"] for r in onset]),
            [abs(r["timing_errors_s"]["primary"])/30.-1. for r in onset]).predict(scale(pool))
        sd=np.sqrt(sd*sd+.05**2)
        log_probability+=np.log(np.clip(ndtr(-mean/sd),1e-12,1.))
        predictions["primary_onset"]=(mean,sd,len(onset))
    prefix = [(r, shoulder_prefix_loss(r)) for r in observations] if stage == "thermal" else []
    prefix = [(r, loss) for r, loss in prefix if loss is not None]
    if complete:
        training = complete
        values = [math.log1p(r["objective"]) for r in complete]
        target = "full-trajectory-objective"
        # Once optimizing the full objective, thermal is a feasibility gate too.
        known = [r for r in observations if "thermal" in constraints(r)]
        mean, sd = GaussianProcess(scale([r["x"] for r in known]),
                                   [constraints(r)["thermal"] for r in known]).predict(scale(pool))
        sd = np.sqrt(sd*sd+.05**2)
        log_probability += np.log(np.clip(ndtr(-mean/sd), 1e-12, 1.))
        predictions["thermal"] = (mean, sd, len(known))
    elif prefix:
        training, values = zip(*prefix)
        target = "observed-burst-front-and-shoulder-prefix"
    else:
        training = [r for r in observations if stage in constraints(r)]
        values = [constraints(r)[stage] for r in training]
        target = stage+"-constraint"
    probability = np.exp(log_probability)
    if training:
        mean, sd = GaussianProcess(scale([r["x"] for r in training]), values).predict(scale(pool))
        ei = expected_improvement(mean, sd, min(values))
        acquisition = ei*probability
        kind = "constrained-expected-improvement"
        if len(observations) % 8 == 7:
            acquisition = sd*probability*(.1+distance)
            kind = "constrained-posterior-uncertainty"
    else:
        # No observations of this future gate: explore uncertainty in the
        # observed gate models, without labeling the missing event a success.
        sd = np.sqrt(sum(v[1]**2 for v in predictions.values()))
        mean = np.zeros(len(pool)); ei = np.zeros(len(pool))
        acquisition = probability*sd*(.1+distance)
        kind = "observed-gate-uncertainty"
    index = int(np.argmax(acquisition))
    info = dict(method="multistart-constrained-gp", proposal_kind=kind,
                refinement_stage=stage, target=target, observations=len(observations),
                target_observations=len(training), feasible_completed=len(complete),
                anchor_sources=[r.get("source") for r in anchors],
                # inf is only a sorting sentinel for an unobserved gate.
                # Persist missing evidence as null, never as a physical score.
                anchor_ranks=[[v if math.isfinite(v) else None for v in anchor_rank(r)]
                              for r in anchors],
                selected_anchor=anchors[owners[index]].get("source"),
                trust_radius_in_focused_region=float(radius[index]),
                earlier_gates_probability=float(probability[index]),
                expected_improvement=float(ei[index]), predicted_target=float(mean[index]),
                posterior_sd=float(sd[index]), acquisition_value=float(acquisition[index]),
                active_parameters=[p[0] for p in SPACE], frozen_parameters=[],
                constraints={g:dict(mean=float(v[0][index]),sd=float(v[1][index]),samples=v[2])
                             for g,v in predictions.items()},
                warning="Prefix evidence is not a complete fit; surrogate SD is not physical uncertainty")
    return pool[index], info
