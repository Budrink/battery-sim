#!/usr/bin/env python3
"""Bounded joint GP calibration of FSRI vent, R1/R2 and gas combustion.

Uses the existing Matérn GP / constrained expected-improvement optimizer.
Pruned runs inform feasibility only; no extrapolated event times or fake tails.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import numpy as np
from calibration.proposal import propose_joint
from calibration.multistart import propose_multistart, select_anchors
from calibrate_r1_gate import ROOT, EXPERIMENT, save, sha
from calibration.model import SPACE, controls, encode, decode, candidate, fingerprint, region_bounds, in_region
from calibration.objective import targets
from calibration.history import import_history, replay_seeds
from calibration.runtime import run_trial


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--history",type=Path,nargs="*",default=[])
    parser.add_argument("--search-region",type=Path,
                        help="JSON coordinate -> [lower, upper]; bounds persist with the search")
    parser.add_argument("--replay-seeds",type=Path,nargs="*",default=[],
                        help="Ordered saved contracts to recalculate on this core before GP proposals; no old scores")
    parser.add_argument("--probe",type=Path,default=ROOT/"build/release-native/battery_sim_chemistry_calibration_probe")
    parser.add_argument("--max-trials",type=int,default=24)
    parser.add_argument("--seed",type=int,default=20261114)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--acquisition",choices=("staged", "multistart-gp"),
                        help="Persisted search policy; may explicitly change on resume without resetting evidence")
    args=parser.parse_args()
    if not 1<=args.max_trials<=48:parser.error("Use a bounded budget of 1..48 new trials")
    if args.resume and args.replay_seeds:parser.error("Resume uses the persisted replay queue")
    if args.resume and args.search_region:parser.error("Resume uses the persisted search region")
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=args.resume)
    base=json.loads(args.source.read_text())
    experiment=np.genfromtxt(EXPERIMENT,delimiter=",",names=True)
    target=targets(experiment);core_hash=sha(args.probe)
    until=3000.
    if args.resume:
        state=json.loads((out/"status.json").read_text())
        if state["status"] not in ("stopped","budget_exhausted"):
            raise ValueError("Only a stopped or budget-exhausted search can resume")
        if state["core_sha256"]!=core_hash or state["source_sha256"]!=sha(args.source):
            raise ValueError("Source/core changed; do not mix incompatible observations")
        if state["experiment_sha256"]!=sha(EXPERIMENT):
            raise ValueError("Experimental data changed")
        if state["search_space"] != [dict(name=n,min=lo,max=hi,transform=mode) for n,lo,hi,mode in SPACE]:
            raise ValueError("Search coordinates changed; import history into a new series")
        args.seed=state["seed"];state["budget"]=args.max_trials
    else:
        save(out/"source.json",base)
        seeds=replay_seeds(args.replay_seeds,base)
        region=json.loads(args.search_region.read_text()) if args.search_region else {}
        bounds=region_bounds(region)
        for replay in seeds:
            if not in_region(replay["x"],bounds):
                raise ValueError(f"Replay seed outside search region: {replay['source']}")
        initial=seeds[0]["x"] if seeds else encode(controls(base,base)).tolist()
        if not in_region(initial,bounds):
            raise ValueError("Supply an initial replay seed inside the search region")
        save(out/"replay-seeds.json",seeds)
        observations,audit=import_history(args.history,base,core_hash,sha(EXPERIMENT),experiment,target)
        save(out/"history-audit.json",audit)
        state=dict(status="starting",stage="joint-bayesian",pid=os.getpid(),trials=[],
                   observations=observations,source=str(args.source.resolve()),
                   replay_seeds=seeds,
                   search_region=region,initial_point=initial,
                   source_sha256=sha(args.source),core_sha256=core_hash,experiment_sha256=sha(EXPERIMENT),
                   seed=args.seed,budget=args.max_trials,targets=target,score_start_s=600.,
                   search_space=[dict(name=n,min=lo,max=hi,transform=mode) for n,lo,hi,mode in SPACE],
                   algorithm="Staged local prefix refinement; then constrained full-trajectory GP",
                   imported_observations=len(observations),fixed_heater=base["conditions"]["heating_protocols"],
                   calibrated=False,validation_passed=False,gas_time_qualified=False,
                   stopping_policy="Observe primary burst >=150s and resolved descent (20s/20K), cap250s; then primary timing30s, front max(2x experiment, experiment+10s), peak build-up max(2x experiment, experiment+20s); thermal/vent/cascade gates; strict native ledgers",
                   provenance="Fresh native runs only; old prefixes contribute observed constraints, never invented times")
        shutil.copy2(args.probe,out/"probe")
    probe=out/"probe"
    bounds=region_bounds(state.get("search_region"))
    initial=state.get("initial_point",encode(controls(base,base)).tolist())
    if sha(probe)!=core_hash:raise ValueError("Archived native executable changed")
    policy=args.acquisition or state.get("acquisition_policy", "staged")
    if policy == "multistart-gp":
        anchors=select_anchors(state["observations"], bounds)
        pending_replays = len(state["trials"]) < len(state.get("replay_seeds", []))
        if not anchors and not pending_replays:
            raise ValueError("Multi-start search requires compatible observations or explicit replays")
        save(out/f"multistart-anchors-before-{len(state['trials']):03d}.json",anchors)
        state["algorithm"]="Multi-anchor constrained GP; all compatible observed prefixes; no sensitivity queue"
    if state.get("acquisition_policy", "staged") != policy:
        state.setdefault("search_policy_changes", []).append(dict(
            before_trial=len(state["trials"]), previous=state.get("acquisition_policy", "staged"), current=policy))
    state["acquisition_policy"]=policy
    stopped=False
    def stop(*_):
        nonlocal stopped
        stopped=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    state.update(status="running",pid=os.getpid());save(out/"status.json",state)
    try:
        for index in range(len(state["trials"]),args.max_trials):
            if stopped: break
            observations=state["observations"]
            seeds=state.get("replay_seeds",[])
            if index<len(seeds):
                replay=seeds[index]
                point=np.asarray(replay["x"])
                parameters=replay["parameters"]
                acquisition=dict(method="saved-parameter-replay-on-current-core",
                                 source=replay["source"],contract_sha256=replay["contract_sha256"],
                                 old_scores_imported=False)
            else:
                if policy == "multistart-gp":
                    point,acquisition=propose_multistart(observations,seed=args.seed,pool_size=4096,bounds=bounds)
                else:
                    point,acquisition=propose_joint(observations,len(SPACE),initial,
                                                   seed=args.seed,pool_size=4096,bounds=bounds)
                parameters=decode(point)
            if not in_region(point,bounds):
                raise ValueError("Proposal escaped the focused search region")
            scene=candidate(base,parameters)
            scene["numerics"]["simulation"]["duration_s"]=until
            proposal=dict(parameters=parameters,x=point.tolist(),acquisition=acquisition,
                 observations=len(observations),seed=args.seed,contract_fingerprint=fingerprint(scene))
            # A malformed search report must not create a phantom empty trial
            # in the monitor. Keep strict JSON validation; do not mask NaNs.
            json.dumps(proposal, allow_nan=False)
            folder=out/f"trial-{index:03d}";folder.mkdir()
            save(folder/"contract.json",scene);save(folder/"parameters.json",parameters)
            save(folder/"proposal.json",proposal)
            state.update(stage="bayesian / "+acquisition["method"],parameters=parameters,
                         acquisition=acquisition,observation_count=len(observations))
            result=run_trial(probe,folder/"contract.json",folder,state,out,experiment,target,until,lambda:stopped)
            result.update(trial=index,parameters=parameters,acquisition=acquisition)
            save(folder/"result.json",result);state["trials"].append(result)
            ev=result["evaluation"]
            if ev["trainable"]:
                state["observations"].append(dict(x=point.tolist(),**ev,wall_s=result["wall_s"],
                   parameters=parameters,source=str(folder)))
            save(out/"observations.json",state["observations"])
            if ev.get("burst_screen_passed"):
                best=state.get("best")
                if best is None or ev["objective"]<best["objective"]:
                    state["best"]=dict(trial=index,objective=ev["objective"],parameters=parameters,
                                       calibrated=False,validation_passed=False)
                    save(out/"best.json",state["best"]);save(out/"best-contract.json",scene)
            # Track lower constraint separately; it is not a qualified best.
            trained=[r for r in state["observations"] if r.get("constraint") is not None]
            if trained:
                best_progress=min(trained,key=lambda r:(r["constraint"],r.get("objective") or 0.))
                save(out/"best-progress.json",best_progress)
            print(json.dumps(dict(trial=index,status=result["status"],reason=result["reason"],
                                  evaluation=ev,parameters=parameters)),flush=True)
            save(out/"status.json",state)
            if result["status"]=="failed" or result["reason"]=="wall_timeout_0.2x":
                state["status"]="needs_numerical_review";break
        else: state["status"]="budget_exhausted"
        if stopped:state["status"]="stopped"
        state.update(active_trial=None,child_pid=None);save(out/"status.json",state)
    except BaseException as error:
        state.update(status="failed",error=str(error),active_trial=None,child_pid=None)
        save(out/"status.json",state)
        raise


if __name__=="__main__":main()
