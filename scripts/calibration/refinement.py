"""Local, staged refinement of observed prefixes, not invented full objectives.

A failed cascade can still supply a useful warm-up/vent/primary anchor. Early
stages freeze combustion; later stages may tune it but retain earlier gates.
All coordinates are normalized (logarithmically for rates and pressure).
"""
import math
import numpy as np
from scipy.special import ndtr
from scipy.stats import qmc
from bounded_bayes import GaussianProcess, expected_improvement
from .model import SPACE

STAGES = ("warmup", "vent", "primary", "secondary", "thermal")
ACTIVE = {"warmup": (2, 3, 8, 10), "vent": (0, 1),
          "primary": (0, 2, 3, 8, 9, 10), "secondary": (1, 4, 5, 6, 7, 8, 9),
          "thermal": (2, 3, 6, 8, 9, 10)}


def constraints(row):
    return row.get("constraint_observations", {})


def select_anchor(observations):
    """Advance only through observed passing gates; unknown != passed."""
    eligible = list(observations)
    for stage in STAGES:
        known = [r for r in eligible if stage in constraints(r)]
        passed = [r for r in known if constraints(r)[stage] <= 0]
        if not passed:
            candidates = known or eligible
            anchor = min(candidates, key=lambda r: constraints(r).get(stage, math.inf))
            return stage, anchor
        eligible = passed
    # Full cooling optimization remains the responsibility of the joint GP.
    return "thermal", min(eligible, key=lambda r: constraints(r)["thermal"])


def _preferred_directions(stage, anchor):
    if stage == "thermal":
        # Cold shoulder: retain more energy locally and unlock more stock.
        sign = 1 if (anchor.get("postburst_bias_k") or 0) <= 0 else -1
        return ((6, -sign), (9, sign), (8, -sign), (8, sign),
                (10, 1), (10, -1), (3, sign), (2, sign), (6, sign), (9, -sign))
    if stage == "primary":
        error = anchor.get("timing_errors_s", {}).get("primary")
        # Missing event after its deadline is late, not a made-up event time.
        sign = -1 if error is not None and error < 0 else 1
        return ((3, sign), (10, 1), (10, -1), (2, sign),
                (8, -sign), (9, sign), (0, -sign))
    if stage == "vent":
        temperature = anchor.get("vent_onset_c")
        sign = 1 if temperature is not None and temperature < 110 else -1
        return ((0, sign), (0, -sign), (1, -1), (1, 1))
    if stage == "warmup":
        sign = -1 if (anchor.get("warmup_bias_k") or 0) >= 0 else 1
        return ((3, sign), (10, -sign), (2, sign), (8, -sign))
    # Test sustained feed and accessible stock before changing all R3 controls.
    return ((8, 1), (9, 1), (8, -1), (9, -1)) + tuple(
        (i, sign) for i in ACTIVE[stage] if i not in (8,9) for sign in (-1,1))


def propose_refinement(observations, *, seed, pool_size, bounds=None):
    lower,upper=bounds if bounds is not None else (np.zeros(len(SPACE)),np.ones(len(SPACE)))
    stage, anchor = select_anchor(observations)
    active = list(ACTIVE[stage]); frozen = [i for i in range(len(SPACE)) if i not in active]
    center = np.asarray(anchor["x"], dtype=float)
    used = np.asarray([r["x"] for r in observations])
    # Only matching fixed parameters establish local directional derivatives.
    # Other historical observations are retained, but cannot be treated as a
    # controlled change of R1/R2 when combustion and fuel energy also changed.
    same_slice = [r for r in observations
                  if np.max(np.abs(np.asarray(r["x"])[frozen]-center[frozen])) < 1e-8]
    local = [r for r in same_slice if stage in constraints(r)]
    failures = sum(any(constraints(r).get(g, 0) > 0 for g in STAGES[:STAGES.index(stage)])
                   for r in same_slice
                   if np.max(np.abs(np.asarray(r["x"])-center)) <= .16)
    # Limit rate changes to roughly 1.6--1.75x initially; narrow near failed gates.
    radius = max(.025, .08 * .7**(failures//2))
    info = dict(method="staged-local-gp-refinement", refinement_stage=stage,
                anchor_source=anchor.get("source"), anchor_x=center.tolist(),
                anchor_constraints=constraints(anchor),
                active_parameters=[SPACE[i][0] for i in active],
                frozen_parameters=[SPACE[i][0] for i in frozen],
                trust_radius=radius, observations=len(observations),
                local_observations=len(local), feasible_completed=0,
                warning="Prefix search hints are not a full fit or physical confidence interval")

    def novel(point):
        return np.min(np.linalg.norm(used-point, axis=1)) > 1e-4

    # Establish interpretable one-coordinate sensitivities before fitting a GP
    # in this slice. Avoid redoing a known failed direction at a smaller step
    # until the opposite rates have been tested.
    if len(local) < len(active)+1:
        for axis, direction in _preferred_directions(stage, anchor):
            others = [i for i in active if i != axis]
            tested = any(np.max(np.abs(np.asarray(r["x"])[others]-center[others]), initial=0) < 1e-8
                         and (np.asarray(r["x"])[axis]-center[axis])*direction > 1e-4
                         for r in same_slice)
            if tested:
                continue
            point = center.copy()
            point[axis] = np.clip(point[axis]+direction*radius, lower[axis], upper[axis])
            if novel(point):
                info.update(proposal_kind="one-parameter-sensitivity",
                            changed_parameter=SPACE[axis][0], direction=direction)
                return point, info

    samples = qmc.Sobol(len(active), scramble=True, seed=(seed+104729*len(observations))%(2**32))
    u = samples.random_base2(int(math.ceil(math.log2(pool_size))))
    pool = np.tile(center, (len(u), 1))
    lo = np.maximum(lower[active], center[active]-radius); hi = np.minimum(upper[active], center[active]+radius)
    pool[:, active] = lo+(hi-lo)*u
    distance = np.min(np.linalg.norm(pool[:, None, :]-used[None, :, :], axis=2), axis=1)
    keep = distance > 1e-4; pool = pool[keep]; distance = distance[keep]
    probability = np.ones(len(pool)); predictions = {}
    # Earlier gates are safeguards, NOT factors for an as-yet unknown cascade.
    for gate in STAGES[:STAGES.index(stage)]:
        known = [r for r in same_slice if gate in constraints(r)]
        if not known:
            continue
        mean, sd = GaussianProcess([np.asarray(r["x"])[active] for r in known],
                                   [constraints(r)[gate] for r in known]).predict(pool[:, active])
        sd = np.sqrt(sd*sd+.05**2)
        probability *= ndtr(-mean/sd)
        predictions[gate] = (mean, sd, len(known))
    if local:
        values = [constraints(r)[stage] for r in local]
        mean, sd = GaussianProcess([np.asarray(r["x"])[active] for r in local], values).predict(pool[:, active])
        improvement = expected_improvement(mean, sd, min(values))
        acquisition = improvement*probability
        predictions[stage] = (mean, sd, len(local))
    else:
        acquisition = probability*distance
    index = int(np.argmax(acquisition))
    info.update(proposal_kind="local-expected-prefix-improvement",
                earlier_gates_probability=float(probability[index]),
                constraints={name:dict(mean=float(v[0][index]),sd=float(v[1][index]),samples=v[2])
                             for name,v in predictions.items()})
    return pool[index], info
