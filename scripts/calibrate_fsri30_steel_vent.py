#!/usr/bin/env python3
"""FSRI steel-cap / safety-vent screen. Fresh starts, fixed geometry and MC settings.

The weak disk is an irreversible safety vent, NOT a re-closing regulator.
Its nominal differential-pressure threshold and area are fitted assumptions.
130 C is an observed venting anchor, never a temperature switch in the solver.
"""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import selectors
import signal
import subprocess
import time

import numpy as np
from calibrate_r1_gate import ROOT, EXPERIMENT, assess, plot, save, sha, shell


def candidate(source, parameters):
    result = copy.deepcopy(source)
    result["name"] = "FSRI30 / steel cap 0.20 mm / safety vent calibration candidate"
    for model in result["battery_models"]:
        steel = model["shell"]
        steel["thickness_m"] = 0.0002
        # Only remove the conductivity/material override, preserve other face properties.
        for face in ("+z", "-z"):
            cap = steel.setdefault("face_materials", {}).setdefault(face, {})
            cap["conductivity_w_per_m_k"] = list(steel["conductivity_w_per_m_k"])
            cap["material_id"] = steel["material_id"]
        model["contents"]["conversion"]["degradation_rate_per_s"] *= parameters["r1_scale"]
    count = 0
    for channel in result["assembly"]["gas_network"]["channels"]:
        if not channel.get("port_id", "").endswith(":case:+z:outer"):
            continue
        law = channel.get("damage_opening", {})
        if law.get("mode") != "stochastic_plate":
            raise ValueError("Expected existing stochastic cap, no silent mechanics conversion")
        law["valve"] = dict(center_m=[0., 0.], radius_m=parameters["radius_m"],
                            pressure_factor=parameters["pressure_pa"] / channel["opening_pressure_pa"])
        count += 1
    if not count:
        raise ValueError("No explicit top-cap routes; cannot attach a valve without a destination")
    control = result["conditions"]["heating_protocols"][0]
    control.update(ramp_k_per_s=.1, proportional_w_per_k=parameters["heater_gain"],
                   feedforward_w=parameters["heater_feedforward_w"])
    # Source describes >=10 K/s and >500 C. Existing controller combines these conditions.
    control.update(cutoff_rate_k_per_s=10., cutoff_temperature_k=773.15)
    result.setdefault("metadata", {})["steel_vent_calibration"] = dict(
        parameters=parameters, calibrated=False, validation_passed=False,
        vent_temperature_anchor_c=130., valve_routes=count,
        assumptions="steel cap as sidewall; irreversible weak disk; no thermal opening trigger",
        changes="cap conductivity; pressure/area of existing valve; 6 C/min experimental heater",
        numerical_limits_unchanged=True)
    return result


def metrics(rows, experiment):
    out = assess(rows, experiment)
    out["vent_onset_c"] = None
    out["vent_onset_s"] = None
    for row in rows:
        vent = row.get("venting", {}).get("B10:case:+z", {})
        if vent.get("valve_open_m2", 0.) > 1e-14 and vent.get("net_out_kg", 0.) > 1e-10:
            # Observable surface proxy at first recorded release; sample spacing <= about 5 s.
            out["vent_onset_c"] = shell(row, "B10")
            out["vent_onset_s"] = row["time_s"]
            out["vent_other_rupture_m2"] = vent["other_rupture_m2"]
            break
    out["sustained_temperature_divergence"] = False
    if rows:
        vent = rows[-1].get("venting",{}).get("B10:case:+z",{})
        out["vent_latest"] = vent
        if len(rows)>1:
            before = rows[-2].get("venting",{}).get("B10:case:+z",{})
            elapsed = rows[-1]["time_s"]-rows[-2]["time_s"]
            if elapsed>0 and "net_out_kg" in vent and "net_out_kg" in before:
                out["vent_mean_net_flow_kg_s"] = (vent["net_out_kg"]-before["net_out_kg"])/elapsed
        pixels = rows[-1].get("valve_pixels",{}).get("B10:case:+z",[])
        out["valve_pixels"] = pixels
    if rows and rows[-1]["time_s"] >= 1500:
        end = rows[-1]["time_s"]
        recent = [r for r in rows if end-25 <= r["time_s"] <= end]
        if len(recent)>2 and recent[-1]["time_s"]-recent[0]["time_s"]>=20:
            times = np.array([r["time_s"] for r in recent])
            model = np.array([shell(r,"B10") for r in recent])
            reference = np.interp(times,experiment["time_s"],experiment["T5_c"])
            error = model-reference
            limits = np.maximum(30., .05*(reference+273.15))
            calm = max(np.max(np.abs(np.diff(model)/np.diff(times))),
                       np.max(np.abs(np.diff(reference)/np.diff(times)))) < 1.
            out["sustained_temperature_divergence"] = bool(calm and
                (np.all(error>limits) or np.all(error < -limits)))
    return out


def prune(m, target):
    t = m["last_s"]
    if 600 <= t < 1400 and abs(m["T5_proxy_c"] - m["T5_exp_c"]) > 30:
        return "warmup_divergence_30K"
    first = m["first_400_s"]
    if first is not None and first < target - 100:
        return "primary_more_than_100s_early"
    if t > target + 100 and first is None:
        return "primary_more_than_100s_late"
    if t >= 1500:
        vent = m.get("vent_onset_c")
        if vent is not None and abs(vent-130.) > 20:
            return "vent_onset_outside_110_150C"
        if vent is None and m["T5_proxy_c"]>150:
            return "no_vent_by_150C"
        # Do not reject a sharp primary peak for height; calm divergence must persist.
        if abs(t-target)>100 and m.get("sustained_temperature_divergence",False):
            return "post1500_sustained_temperature_divergence"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--probe", type=Path, default=ROOT/"build/release-native/battery_sim_chemistry_calibration_probe")
    parser.add_argument("--max-trials", type=int, default=9)
    parser.add_argument("--until", type=float, default=3000.)
    parser.add_argument("--freeze-heater", action="store_true",
                        help="Retain the independently fitted heater; tune vent and R1 only")
    parser.add_argument("--resume", action="store_true",
                        help="Resume a stopped screen; retain prefixes and restart interrupted candidate")
    args = parser.parse_args()
    if not 1 <= args.max_trials <= 18:
        raise ValueError("Bounded screen requires 1..18 trials")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=args.resume)
    source = json.loads((out/"source.json" if args.resume else args.source).read_text())
    if not args.resume:
        save(out/"source.json", source)
    exp = np.genfromtxt(EXPERIMENT, delimiter=",", names=True)
    target = float(exp["time_s"][np.flatnonzero(exp["T5_c"] >= 400.)[0]])
    controller = source["conditions"]["heating_protocols"][0]
    params = dict(pressure_pa=400000., radius_m=.001, r1_scale=1.,
                  heater_gain=controller["proportional_w_per_k"],
                  heater_feedforward_w=controller["feedforward_w"])
    state = dict(status="running", pid=os.getpid(), source=str(args.source.resolve()),
                 source_sha256=sha(args.source), core_sha256=sha(args.probe),
                 experiment_sha256=sha(EXPERIMENT), target_first_400_s=target,
                 calibrated=False, validation_passed=False, gas_time_qualified=False,
                 trials=[], stage="vent-onset-and-warmup",
                 freeze_heater=args.freeze_heater, score_start_s=600.)
    if args.resume:
        previous = json.loads((out/"status.json").read_text())
        if previous["status"] != "stopped":
            raise ValueError("Only an explicitly stopped screen can resume")
        params = previous["parameters"].copy()
        previous.setdefault("controller_restarts", []).append(dict(
            old_core_sha256=previous["core_sha256"], new_core_sha256=sha(args.probe),
            reason="Read-only valve telemetry and stricter post-1500 early rejection"))
        state = previous
        state.update(status="running",pid=os.getpid(),core_sha256=sha(args.probe))
        args.freeze_heater = args.freeze_heater or state.get("freeze_heater", False)
        state.update(freeze_heater=args.freeze_heater, score_start_s=600.)
    state["early_stop_policy"] = dict(after_s=1500,temperature_floor_k=30,
        relative_kelvin=.05,persistence_s=20,vent_onset_range_c=[110,150],
        primary_timing_limit_s=100)
    save(out/"status.json", state)
    stopping = False
    child = None
    def stop(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    best = None
    try:
        for trial in range(len(state["trials"]), args.max_trials):
            if stopping:
                break
            folder = out/f"trial-{trial:03d}"
            folder.mkdir()
            contract = candidate(source, params)
            contract["numerics"]["simulation"]["duration_s"] = args.until
            save(folder/"contract.json", contract)
            save(folder/"parameters.json", params)
            rows, reason, solver_status = [], None, None
            start = time.monotonic()
            last_plot = start
            terminate_time = None
            with (folder/"stderr.log").open("w") as err, (folder/"trajectory.jsonl").open("w") as raw:
                child = subprocess.Popen([str(args.probe), str(folder/"contract.json"), str(args.until)],
                                         stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1)
                state.update(active_trial=str(folder), child_pid=child.pid, parameters=params.copy())
                save(out/"status.json", state)
                selector = selectors.DefaultSelector()
                selector.register(child.stdout, selectors.EVENT_READ)
                while True:
                    elapsed = time.monotonic() - start
                    if stopping and reason is None:
                        reason = "user_stop"
                    if elapsed > args.until*5+120 and reason is None:
                        reason = "wall_timeout_0.2x"
                    if reason and terminate_time is None and child.poll() is None:
                        child.terminate()
                        terminate_time = time.monotonic()
                    if terminate_time and time.monotonic()-terminate_time > 20 and child.poll() is None:
                        child.kill()
                    ready = selector.select(1.)
                    if not ready:
                        if child.poll() is not None:
                            break
                        continue
                    line = child.stdout.readline()
                    if not line:
                        break
                    raw.write(line)
                    raw.flush()
                    row = json.loads(line)
                    if "batteries" not in row:
                        solver_status = row
                        continue
                    rows.append(row)
                    m = metrics(rows, exp)
                    state.update(progress=m, wall_s=elapsed)
                    save(out/"status.json", state)
                    if reason is None:
                        reason = prune(m, target)
                    if time.monotonic()-last_plot > 30:
                        plot(rows, exp, out/"latest-comparison.png", f"Steel cap / trial {trial}: {params}")
                        last_plot = time.monotonic()
                selector.close()
                child.wait(timeout=25)
            m = metrics(rows, exp)
            result = dict(trial=trial, parameters=params.copy(), metrics=m, reason=reason,
                          solver_status=solver_status, wall_s=time.monotonic()-start,
                          status="pruned" if reason else "completed" if child.returncode==0 else "failed")
            save(folder/"result.json", result)
            plot(rows, exp, folder/"comparison.png", f"Steel cap / trial {trial}: {params}")
            plot(rows, exp, out/"latest-comparison.png", f"Steel cap / trial {trial}: {params}")
            state["trials"].append(result)
            print(json.dumps(result), flush=True)
            save(out/"status.json", state)
            if result["status"] == "failed" or not rows or stopping:
                break
            # Do not tune physical parameters around failed conservation/solver checks.
            bias = m.get("warmup_bias_k")
            vent = m.get("vent_onset_c")
            if not args.freeze_heater and bias is not None and abs(bias) > 8:
                state["stage"] = "heater-response"
                params["heater_gain"] = min(4., max(.03, params["heater_gain"]*math.exp(-max(-.4,min(.4,bias/70)))))
                params["heater_feedforward_w"] = min(15., max(0., params["heater_feedforward_w"]-bias*.03))
            elif vent is None or abs(vent-130.) > 10.:
                state["stage"] = "vent-pressure"
                error = (vent-130.) if vent is not None else 40.
                params["pressure_pa"] = min(2e6, max(5000., params["pressure_pa"]*
                    math.exp(-max(-math.log(3),min(math.log(3),error/40)))))
            elif m.get("first_400_s") is None or abs(m["first_400_s"]-target) > 30:
                state["stage"] = "R1-onset-with-vent"
                event = m["first_400_s"] or m["last_s"]+100
                params["r1_scale"] = min(100., max(.01, params["r1_scale"]*
                    math.exp(max(-math.log(2),min(math.log(2),(event-target)*.003)))))
            else:
                # Never prefer a shoulder/tail while the secondary burst is missing.
                secondary = m.get("secondary_proxy_400_s")
                secondary_target = float(exp["time_s"][np.flatnonzero(
                    (exp["time_s"] > 1900.) & (exp["T4_c"] >= 400.))[0]])
                if secondary is None or abs(secondary-secondary_target) > 100:
                    state["stage"] = "cascade-mismatch-requires-route-review"
                    break
                state["stage"] = "vent-throughput-bracket"
                score = (m.get("shoulder_rmse_k") or 1000.) + abs(m["first_400_s"]-target)
                if best is None or score < best["score"]:
                    best = dict(score=score, trial=trial, parameters=params.copy())
                    save(out/"best-candidate.json", best)
                # Effective area is unknown. Test smaller/larger disks at fixed Cd.
                params = best["parameters"].copy()
                params["radius_m"] = .0007 if trial % 2 == 0 else .0014
        state.update(status="stopped" if stopping else "screen_finished",
                     active_trial=None, child_pid=None)
        save(out/"status.json", state)
    except BaseException as error:
        if child and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        state.update(status="failed", error=str(error))
        save(out/"status.json", state)
        raise


if __name__ == "__main__":
    main()
