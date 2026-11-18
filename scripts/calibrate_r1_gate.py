#!/usr/bin/env python3
"""Bounded fresh-start R1-gated calibration screen, never a validated profile.

Keeps geometry, materials, R2/R3 and gas transport fixed. First fit the heater
warmup, then bracket R1 onset. The gas clock qualification is a separate gate.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import selectors
import signal
import subprocess
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "data/visualization/fsri30-plots-3000/experimental-temperatures-c.csv"
PROBE = ROOT / "build/dev/battery_sim_chemistry_calibration_probe"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def shell(row, cell):
    return row["shells_c"].get(cell + ":case:+x", row["batteries"][cell]["observed_c"])


def assess(rows, exp):
    if not rows:
        return {}
    t = np.array([r["time_s"] for r in rows])
    y = np.array([shell(r, "B10") for r in rows])
    ref = np.interp(t, exp["time_s"], exp["T5_c"])
    # Fixed-time interpolation grid avoids weighting regions by adaptive dt.
    grid = np.arange(200., min(900., t[-1]) + 1e-6, 5.)
    error = np.interp(grid, t, y) - np.interp(grid, exp["time_s"], exp["T5_c"])
    def crossing(values, threshold=400.):
        for i in range(1, len(t)):
            if values[i - 1] < threshold <= values[i]:
                return float(t[i - 1] + (t[i] - t[i - 1]) *
                             (threshold - values[i - 1]) / (values[i] - values[i - 1]))
        return None
    secondary = np.array([max(shell(r,"B17"), shell(r,"B18")) for r in rows])
    shoulder_grid=np.arange(1860.,min(2100.,t[-1])+1e-6,5.)
    shoulder_error=np.interp(shoulder_grid,t,y)-np.interp(shoulder_grid,exp["time_s"],exp["T5_c"])
    return dict(last_s=float(t[-1]), T5_proxy_c=float(y[-1]), T5_exp_c=float(ref[-1]),
        warmup_bias_k=float(error.mean()) if len(error) else None,
        warmup_rmse_k=float(np.sqrt(np.mean(error**2))) if len(error) else None,
        first_400_s=crossing(y), secondary_proxy_400_s=crossing(secondary),
        shoulder_rmse_k=float(np.sqrt(np.mean(shoulder_error**2))) if len(shoulder_error) else None)


def plot(rows, exp, destination, label):
    if not rows:
        return
    t=[r["time_s"] for r in rows]
    fig,axes=plt.subplots(2,1,figsize=(12,8),constrained_layout=True)
    for ax in axes:
        ax.plot(exp["time_s"],exp["T5_c"],color="black",label="Experiment T5 (heated cell)",lw=1)
        ax.plot(t,[shell(r,"B10") for r in rows],label="Model B10 shell +x proxy",color="C1")
        ax.plot(exp["time_s"],exp["T4_c"],color="C3",alpha=.45,label="Experiment T4 (location uncertain)",lw=.8)
        for cell in ("B17","B18"):
            ax.plot(t,[shell(r,cell) for r in rows],label=f"Model {cell} shell +x",lw=1)
        ax.set_ylabel("Temperature, C");ax.grid(alpha=.25)
    axes[0].set_xlim(0,3000);axes[0].set_ylim(0,1200);axes[0].legend(fontsize=8,ncol=2)
    axes[1].set_xlim(1500,2350);axes[1].set_ylim(0,1200);axes[1].set_xlabel("Physical time, s (no time alignment)")
    fig.suptitle(label+"\nR1-gated chemistry / gas-clock qualification pending / candidate only")
    fig.savefig(destination,dpi=140);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--max-trials",type=int,default=6)
    parser.add_argument("--until",type=float,default=2400.)
    args=parser.parse_args()
    if not 1<=args.max_trials<=12:raise ValueError("Bounded search: 1..12 trials")
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    base=json.loads(args.source.read_text());save(out/"source.json",base)
    exp=np.genfromtxt(EXPERIMENT,delimiter=",",names=True)
    target=float(exp["time_s"][np.flatnonzero(exp["T5_c"]>=400.)[0]])
    second=float(exp["time_s"][np.flatnonzero((exp["time_s"]>1900.) & (exp["T4_c"]>=400.))[0]])
    state=dict(status="running",pid=os.getpid(),source=str(args.source.resolve()),
        source_sha256=sha(args.source),core_sha256=sha(PROBE),experiment_sha256=sha(EXPERIMENT),
        target_first_400_s=target,target_secondary_400_s=second,calibrated=False,validation_passed=False,
        gas_time_qualified=False,stage="warmup-and-R1-onset",trials=[])
    save(out/"status.json",state)
    controller=base["conditions"]["heating_protocols"][0]
    gain=controller["proportional_w_per_k"];feed=controller["feedforward_w"];r1=1.
    stopping=False
    def stop(*_):
        nonlocal stopping
        stopping=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    child=None
    try:
        for trial in range(args.max_trials):
            if stopping:break
            folder=out/f"trial-{trial:03d}";folder.mkdir()
            candidate=copy.deepcopy(base)
            candidate["name"]+=f" / R1-gated candidate {trial} (uncalibrated)"
            for model in candidate["battery_models"]:
                model["contents"]["conversion"]["degradation_rate_per_s"]*=r1
            control=candidate["conditions"]["heating_protocols"][0]
            control["proportional_w_per_k"]=gain;control["feedforward_w"]=feed
            candidate["numerics"]["simulation"]["duration_s"]=args.until
            save(folder/"contract.json",candidate)
            parameters=dict(r1_multiplier=r1,heater_gain=gain,heater_feedforward_w=feed)
            save(folder/"parameters.json",parameters)
            rows=[];reason=None;metrics={};started=time.monotonic();last_plot=started
            with (folder/"stderr.log").open("w") as err, (folder/"trajectory.jsonl").open("w") as raw:
                child=subprocess.Popen([str(PROBE),str(folder/"contract.json"),str(args.until)],
                    stdout=subprocess.PIPE,stderr=err,text=True,bufsize=1)
                state.update(active_trial=str(folder),child_pid=child.pid,parameters=parameters)
                save(out/"status.json",state)
                selector=selectors.DefaultSelector();selector.register(child.stdout,selectors.EVENT_READ)
                terminated_at=None
                while True:
                    if stopping and reason is None:reason="user_stop"
                    elapsed=time.monotonic()-started
                    if elapsed>args.until*5+120 and reason is None:reason="wall_timeout_below_0.2x"
                    if reason and terminated_at is None and child.poll() is None:
                        child.terminate();terminated_at=time.monotonic()
                    if terminated_at and time.monotonic()-terminated_at>30 and child.poll() is None:
                        child.kill()
                    ready=selector.select(1.)
                    if not ready:
                        if child.poll() is not None:break
                        continue
                    line=child.stdout.readline()
                    if not line:break
                    raw.write(line);raw.flush()
                    row=json.loads(line)
                    if "batteries" not in row:
                        state["solver_status"]=row;continue
                    rows.append(row);metrics=assess(rows,exp);t=row["time_s"]
                    state.update(progress=metrics,wall_s=elapsed)
                    save(out/"status.json",state)
                    if reason is None:
                        if t>=300 and t<1400 and abs(metrics["T5_proxy_c"]-metrics["T5_exp_c"])>30:
                            reason="warmup_divergence_30K"
                        elif metrics["first_400_s"] is not None and metrics["first_400_s"]<target-100:
                            reason="primary_more_than_100s_early"
                        elif t>target+100 and metrics["first_400_s"] is None:
                            reason="primary_more_than_100s_late"
                        elif metrics["secondary_proxy_400_s"] is not None and metrics["secondary_proxy_400_s"]<second-100:
                            reason="secondary_more_than_100s_early"
                        elif t>second+100 and metrics["secondary_proxy_400_s"] is None:
                            reason="secondary_more_than_100s_late"
                    if time.monotonic()-last_plot>25:
                        plot(rows,exp,out/"latest-comparison.png",f"Trial {trial}: {parameters}")
                        last_plot=time.monotonic()
                selector.close();child.wait(timeout=35)
            result=dict(trial=trial,parameters=parameters,metrics=metrics,reason=reason,
                status="pruned" if reason else "completed" if child.returncode==0 else "failed",
                returncode=child.returncode,wall_s=time.monotonic()-started)
            save(folder/"result.json",result)
            plot(rows,exp,folder/"comparison.png",f"Trial {trial}: {parameters}")
            plot(rows,exp,out/"latest-comparison.png",f"Trial {trial}: {parameters}")
            state["trials"].append(result);save(out/"status.json",state)
            print(json.dumps(result),flush=True)
            if result["status"]=="failed" or stopping:break
            # Do not tune transport/R3 against a numerically unqualified clock.
            # Once warmup/onset is reasonable, preserve the candidate for that gate.
            bias=metrics.get("warmup_bias_k")
            if bias is not None and abs(bias)>8:
                correction=math.exp(-max(-.4,min(.4,bias/70.)))
                gain=max(.03,min(2.,gain*correction))
                feed=max(0.,min(15.,feed-bias*gain*.35))
            else:
                first=metrics.get("first_400_s")
                if first is not None and abs(first-target)<=30:
                    state["stage"]="onset-candidate-awaits-gas-time-qualification";break
                offset=(first if first is not None else metrics["last_s"]+100)-target
                multiplier=math.exp(max(-math.log(4),min(math.log(4),offset*.005)))
                r1=max(.01,min(1000.,r1*multiplier))
        state.update(status="stopped" if stopping else "screen_finished",active_trial=None,child_pid=None)
        save(out/"status.json",state)
    except BaseException as exc:
        if child and child.poll() is None:
            child.terminate()
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:child.kill();child.wait()
        state.update(status="failed",error=str(exc));save(out/"status.json",state)
        raise


if __name__=="__main__":main()
