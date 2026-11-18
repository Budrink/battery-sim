#!/usr/bin/env python3
"""Heater-only fresh-start screen. Fixed chemistry, steel caps, valve and geometry."""
import argparse
import copy
import json
import os
from pathlib import Path
import selectors
import signal
import subprocess
import time
import numpy as np
from scipy.optimize import lsq_linear, least_squares
from calibrate_r1_gate import ROOT, EXPERIMENT, save, sha, shell
import matplotlib.pyplot as plt

PROBE = ROOT/"build/release-native/battery_sim_chemistry_calibration_probe"


def heater_candidate(source, gain, feed):
    result = copy.deepcopy(source)
    h = result["conditions"]["heating_protocols"][0]
    h["proportional_w_per_k"] = gain
    h["feedforward_w"] = feed
    return result


def warmup_metrics(rows, experiment, score_start_s=600.):
    if not rows:
        return {}
    t = np.array([r["time_s"] for r in rows])
    grid = np.arange(0, min(1500.,t[-1])+1e-6,5.)
    y = np.interp(grid,t,[shell(r,"B10") for r in rows])
    ref = np.interp(grid,experiment["time_s"],experiment["T5_c"])
    err = y-ref
    tail = grid>=200
    scored = err[grid>=score_start_s]
    return dict(last_s=float(t[-1]),temperature_c=float(y[-1]),experiment_c=float(ref[-1]),
        score_start_s=score_start_s,
        score_rmse_k=float(np.sqrt(np.mean(scored**2))) if scored.size else None,
        score_max_abs_k=float(np.max(np.abs(scored))) if scored.size else None,
        score_bias_k=float(np.mean(scored)) if scored.size else None,
        rmse_k=float(np.sqrt(np.mean(err**2))),max_abs_k=float(np.max(np.abs(err))),
        bias_k=float(np.mean(err[tail])) if tail.any() else None,
        final_error_k=float(err[-1]),R2_j=rows[-1]["batteries"]["B10"]["R2_j"])


def proposal(paths, exp, score_start_s=600.):
    # Empirical low-temperature response dT/dt = a*P - b*(T-25).
    # Only proposes controls; never replaces CUDA physics.
    design=[]; target=[]
    for path in paths:
        rows=[json.loads(line) for line in path.read_text().splitlines() if '"batteries"' in line]
        rows=[r for r in rows if 80<=r["time_s"]<=900]
        if len(rows)<10:
            continue
        t=np.array([r["time_s"] for r in rows])
        h=[next(iter(r["heaters"].values())) for r in rows]
        temp=np.array([v["sensor_c"]-25 for v in h])
        power=np.array([v["power_w"] for v in h])
        dt=t[4:]-t[:-4]
        design.extend(np.column_stack([(power[4:]+power[:-4])/2,-(temp[4:]+temp[:-4])/2]))
        target.extend((temp[4:]-temp[:-4])/dt)
    a,b=lsq_linear(design,target,bounds=(0,np.inf)).x
    grid=np.arange(score_start_s,1401.,5.)
    truth=np.interp(grid,exp["time_s"],exp["T5_c"])
    def predict(p):
        gain,feed=p; rate=b+a*gain; slope=a*gain*.1/rate
        return 25+slope*grid+(a*feed-slope)/rate*(-np.expm1(-rate*grid))
    fit=least_squares(lambda p:predict(p)-truth,[.2,0.],bounds=([.03,0.],[2.,10.]))
    return dict(gain=float(fit.x[0]),feedforward_w=float(fit.x[1]),
        surrogate_a=float(a),surrogate_b=float(b),
        estimated_rmse_k=float(np.sqrt(np.mean((predict(fit.x)-truth)**2))),
        warning="Empirical proposal only; full native confirmation required")


def chart(rows, exp, path, score_start_s=600.):
    if not rows:return
    t=[r["time_s"] for r in rows]
    y=[shell(r,"B10") for r in rows]
    ref=np.interp(t,exp["time_s"],exp["T5_c"])
    fig,axes=plt.subplots(3,1,figsize=(11,9),sharex=True,constrained_layout=True)
    axes[0].plot(exp["time_s"],exp["T5_c"],color="black",label="Experiment T5")
    axes[0].plot(t,y,label="Model B10 shell (proxy)")
    axes[0].set_ylabel("Temperature, C");axes[0].legend()
    axes[1].plot(t,np.array(y)-ref);axes[1].axhline(0,color="black",lw=.6)
    axes[1].set_ylabel("Model - experiment, K")
    axes[2].plot(t,[next(iter(r["heaters"].values()))["power_w"] for r in rows],label="Heater power")
    axes[2].plot(t,[r["batteries"]["B10"]["R2_w"] for r in rows],label="R2 power")
    axes[2].set_ylabel("Power, W");axes[2].legend();axes[2].set_xlabel("Time, s; no time shift")
    for ax in axes:
        ax.grid(alpha=.3);ax.set_xlim(0,1500)
        ax.axvspan(0,score_start_s,color="grey",alpha=.12)
    axes[0].set_ylim(15,200)
    fig.suptitle("Heater-only calibration / chemistry and valve fixed / cascade not qualified")
    fig.savefig(path,dpi=140);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--training",type=Path,nargs="+",required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--max-trials",type=int,default=4)
    p.add_argument("--score-start-s",type=float,default=600.,
                   help="Ignore heater startup for fitting/acceptance; still simulate and plot it")
    args=p.parse_args()
    if not 0<=args.score_start_s<1400:
        p.error("--score-start-s must be in [0, 1400)")
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    source=json.loads(args.source.read_text());save(out/"source.json",source)
    exp=np.genfromtxt(EXPERIMENT,delimiter=",",names=True)
    initial=proposal(args.training,exp,args.score_start_s);save(out/"proposal.json",initial)
    gain,feed=initial["gain"],initial["feedforward_w"]
    if feed<1e-8:feed=0.
    state=dict(status="running",stage="heater-only",pid=os.getpid(),trials=[],
        source=str(args.source.resolve()),source_sha256=sha(args.source),core_sha256=sha(PROBE),
        experiment_sha256=sha(EXPERIMENT),training=[dict(path=str(x),sha256=sha(x)) for x in args.training],
        fixed="All physics, chemistry, valve, geometry, ramp, initial setpoint, cutoff, numerical limits",
        score_start_s=args.score_start_s,calibrated=False,validation_passed=False)
    stop=False;child=None;best=None
    def interrupt(*_):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGINT,interrupt)
    try:
        for i in range(args.max_trials):
            if stop:break
            folder=out/f"trial-{i:03d}";folder.mkdir()
            contract=heater_candidate(source,gain,feed)
            save(folder/"contract.json",contract)
            rows=[];reason=None;terminal=None;start=time.monotonic();last_plot=start;term=None
            with (folder/"trajectory.jsonl").open("w") as raw,(folder/"stderr.log").open("w") as err:
                child=subprocess.Popen([str(PROBE),str(folder/"contract.json"),"1500"],
                    stdout=subprocess.PIPE,stderr=err,text=True,bufsize=1)
                state.update(active_trial=str(folder),child_pid=child.pid,gain=gain,feedforward_w=feed)
                save(out/"status.json",state)
                selector=selectors.DefaultSelector();selector.register(child.stdout,selectors.EVENT_READ)
                while True:
                    if stop and reason is None:reason="user_stop"
                    if time.monotonic()-start>7500 and reason is None:reason="timeout"
                    if reason and term is None and child.poll() is None:
                        child.terminate();term=time.monotonic()
                    if term and time.monotonic()-term>20 and child.poll() is None:child.kill()
                    if not selector.select(1.):
                        if child.poll() is not None:break
                        continue
                    line=child.stdout.readline()
                    if not line:break
                    raw.write(line);raw.flush();r=json.loads(line)
                    if "batteries" not in r:terminal=r;continue
                    rows.append(r);m=warmup_metrics(rows,exp,args.score_start_s)
                    state.update(progress=m,wall_s=time.monotonic()-start);save(out/"status.json",state)
                    if reason is None and m["last_s"]>=args.score_start_s and abs(m["final_error_k"])>30:
                        reason="warmup_divergence_30K"
                    if time.monotonic()-last_plot>30:
                        chart(rows,exp,out/"latest-comparison.png",args.score_start_s);last_plot=time.monotonic()
                selector.close();child.wait(timeout=25)
            m=warmup_metrics(rows,exp,args.score_start_s)
            result=dict(trial=i,gain=gain,feedforward_w=feed,metrics=m,reason=reason,
                status="pruned" if reason else "completed" if child.returncode==0 else "failed",
                terminal=terminal,wall_s=time.monotonic()-start)
            state["trials"].append(result);save(folder/"result.json",result)
            chart(rows,exp,folder/"comparison.png",args.score_start_s)
            chart(rows,exp,out/"latest-comparison.png",args.score_start_s)
            print(json.dumps(result),flush=True);save(out/"status.json",state)
            if stop or result["status"]=="failed" or not rows:break
            if m["last_s"]>=1499 and (best is None or m["score_rmse_k"]<best["metrics"]["score_rmse_k"]):
                best=result;save(out/"best.json",best);save(out/"best-contract.json",contract)
            if m["last_s"]>=1499 and m["score_rmse_k"]<=5 and m["score_max_abs_k"]<=10:
                state["stage"]="heater-accepted-cascade-not-qualified";break
            # Secant correction of established warmup only. Startup is not fitted.
            same=[r for r in state["trials"] if r["feedforward_w"]==feed and
                  r["metrics"].get("score_bias_k") is not None]
            if len(same)>=2 and abs(same[-1]["metrics"]["score_bias_k"]-same[-2]["metrics"]["score_bias_k"])>1e-5:
                x,y=same[-2],same[-1]
                proposed=gain-y["metrics"]["score_bias_k"]*(gain-x["gain"])/(y["metrics"]["score_bias_k"]-x["metrics"]["score_bias_k"])
            else:
                proposed=gain*np.exp(-np.clip((m["score_bias_k"] or 0.)/70,-.3,.3))
            gain=float(np.clip(proposed,max(.03,gain*.6),min(2.,gain*1.5)))
        state.update(status="stopped" if stop else "finished",active_trial=None,child_pid=None,best=best)
        save(out/"status.json",state)
    except BaseException as error:
        if child and child.poll() is None:
            child.terminate()
            try:child.wait(timeout=20)
            except subprocess.TimeoutExpired:child.kill();child.wait()
        state.update(status="failed",error=str(error));save(out/"status.json",state)
        raise


if __name__=="__main__":main()
