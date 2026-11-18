#!/usr/bin/env python3
"""Qualify repeated interval sampling, including nonlinear feedback.

Research only. Unlike the one-step CUDA probe, each realization rebuilds its
operator from its OWN previous sampled state. Frozen ensemble-mean operators
would hide feedback bias. Reference substeps are never candidate MC sweeps.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from probe_gas_large_step import Fixture, collocation, dae_reference


def validate_transition(matrix):
    matrix = np.asarray(matrix)
    if not np.all(np.isfinite(matrix)) or np.min(matrix) < 0:
        raise ValueError("Negative/nonfinite transition; clipping is forbidden")
    if np.max(abs(matrix.sum(axis=0) - 1)) > 1e-10:
        raise ValueError("Nonconservative transition")
    return matrix


def scatter(inventory, mass_p, heat_p, packets, rng):
    """Same stratified conditional sampling as nonlinear_mc.cu, no averaging."""
    result = np.zeros_like(inventory)
    for source in range(4):
        u = (np.arange(packets) + rng.random()) / packets
        for field in range(len(inventory)):
            p = heat_p if field == 1 else mass_p
            destinations = np.searchsorted(np.cumsum(p[:, source]), u, side="right")
            if np.max(destinations) >= 4:
                raise ValueError("Transition CDF does not cover sample")
            result[field] += np.bincount(destinations, minlength=4) * (inventory[field, source] / packets)
    if np.min(result) < 0 or np.min(result[:2]) <= 0:
        raise ValueError("Endpoint produced vacuum/invalid inventory")
    balance = np.max(abs(result.sum(axis=1) - inventory.sum(axis=1)) /
                     np.maximum(inventory.sum(axis=1), 1e-300))
    if balance > 1e-12:
        raise ValueError(f"Sampling ledger error {balance:g}")
    return result, float(balance)


def fixture(name):
    if name == "pressure":
        return Fixture(name, [300]*4, [4, 1, 1, 1])
    if name == "hot":
        return Fixture(name, [873.15, 298.15, 298.15, 298.15], [1]*4)
    if name == "lte":
        return Fixture(name, [873.15, 298.15, 298.15, 298.15], [1]*4, capacity=100.)
    if name == "unequal":
        return Fixture(name, [600, 400, 300, 300], [3, 1, 1, 1], volumes=[.5, 1, 2, 4])
    return Fixture(name, [873.15, 298.15, 298.15, 298.15], [4, 1, 1, 1], blocked=True)


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    f = fixture(args.case)
    f.k *= args.conductance_scale
    times = np.arange(1, args.steps+1) * args.dt
    with (args.output / "results.jsonl").open("w") as log:
        def record(**item):
            line = json.dumps(item, allow_nan=False)
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()
        start = time.monotonic()
        refs = [dae_reference(f, times, tol) for tol in (1e-6, 1e-8)]
        reference_error = float(np.max(abs(refs[0]-refs[1])/refs[1]))
        if reference_error > 1e-4:
            raise ValueError(f"Reference unconverged: {reference_error:g}")
        rt, rp = [], []
        for y in refs[1].T:
            t, p = f.observables(y)
            rt.append(t); rp.append(p)
        rt, rp = np.array(rt), np.array(rp)
        record(kind="reference", case=args.case, dt_s=args.dt, steps=args.steps,
               reference_relative_difference=reference_error, wall_s=time.monotonic()-start)
        temperatures, pressures, histories = [], [], []
        failures = []
        for replica in range(args.replicas):
            rng = np.random.default_rng(args.seed + replica)
            y = np.zeros((6, 4))
            y[0], y[1] = f.initial[:4], f.initial[4:]
            y[2, 0] = 1.
            y[3], y[4], y[5] = .2*y[0], .1*y[0], .3*y[0]
            states, ts, ps = [], [], []
            maximum_balance = 0.
            started = time.monotonic()
            for step in range(args.steps):
                try:
                    diagnostic = {}
                    collocation(f, y[:2].ravel(), args.dt, args.stages, diagnostic,time_power=args.time_power)
                    pm = validate_transition(diagnostic["mass_operator"])
                    pe = validate_transition(diagnostic["energy_operator"])
                    y, balance = scatter(y, pm, pe, args.packets, rng)
                    maximum_balance = max(maximum_balance, balance)
                    if args.case == "blocked" and np.any(y[2, 2:] != 0):
                        raise ValueError("Tracer crossed blocked face")
                    t, p = f.observables(y[:2].ravel())
                    ts.append(t); ps.append(p); states.append(y.copy())
                except (ValueError, RuntimeError, FloatingPointError) as error:
                    failures.append(dict(replica=replica, step=step, error=str(error)))
                    record(kind="failure", **failures[-1], state=y.tolist())
                    break
            # Failed realizations are NOT discarded from a claimed mean.
            if len(states) == args.steps:
                temperatures.append(ts); pressures.append(ps); histories.append(states)
            record(kind="replica", replica=replica, completed_steps=len(states),
                   max_balance_error=maximum_balance, wall_s=time.monotonic()-started)
        np.savez(args.output / "trajectories.npz", time_s=times, reference=refs[1],
                 temperatures=temperatures, pressures=pressures, inventories=histories)
        summary = dict(kind="summary", production_enabled=False, case=args.case,
                       dt_s=args.dt, steps=args.steps, replicas=args.replicas,
                       packets=args.packets, stages=args.stages, seed=args.seed,
                       time_map_power=args.time_power,
                       conductance_scale=args.conductance_scale, failures=len(failures),
                       wall_s=time.monotonic()-start,
                       scope="Per-realization nonlinear feedback; no flow memory or full fixture yet")
        if not failures:
            temp, pressure = np.array(temperatures), np.array(pressures)
            mt, mp = temp.mean(axis=0), pressure.mean(axis=0)
            summary.update(max_temperature_relative_error=float(np.max(abs(mt-rt)/rt)),
                           max_pressure_relative_error=float(np.max(abs(mp-rp)/rp)),
                           max_temperature_standard_error=float(np.max(temp.std(axis=0, ddof=1)/
                               np.sqrt(args.replicas)/rt)))
            # Discrete endpoint average, NOT an exact trailing 1 s observation.
            summary["endpoint_average_temperature_relative_error"] = float(
                np.max(abs(mt.mean(axis=0)-rt.mean(axis=0))/rt.mean(axis=0)))
            # Confidence must fit INSIDE 1%, not be added to the allowed error.
            st = temp.std(axis=0, ddof=1)/np.sqrt(args.replicas)
            sp = pressure.std(axis=0, ddof=1)/np.sqrt(args.replicas)
            summary["temperature_error_bound_4sem"] = float(np.max((abs(mt-rt)+4*st)/rt))
            summary["pressure_error_bound_4sem"] = float(np.max((abs(mp-rp)+4*sp)/rp))
            summary["within_one_percent"] = max(summary["temperature_error_bound_4sem"],
                                                summary["pressure_error_bound_4sem"]) < .01
        else:
            summary["within_one_percent"] = False
        record(**summary)
        return 0 if summary["within_one_percent"] else 2


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--case", choices=("pressure", "hot", "lte", "unequal", "blocked"), default="hot")
    p.add_argument("--dt", type=float, default=.2)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--replicas", type=int, default=32)
    p.add_argument("--packets", type=int, default=32)
    p.add_argument("--stages", type=int, choices=(3, 5, 7, 9, 13), default=7)
    p.add_argument("--time-power", type=int, choices=(1, 2, 3), default=1)
    p.add_argument("--conductance-scale", type=float, default=1.)
    p.add_argument("--seed", type=int, default=4167)
    a = p.parse_args()
    if a.dt <= 0 or not np.isfinite(a.dt) or a.steps < 1 or a.replicas < 2 or a.packets < 1:
        p.error("Positive interval, step/packet counts and at least two replicas required")
    if a.conductance_scale <= 0 or not np.isfinite(a.conductance_scale):
        p.error("Positive finite conductance scale required")
    raise SystemExit(main(a))
