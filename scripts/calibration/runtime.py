"""One supervised native run. Atomic status for GUI, no numerical policy overrides."""
import json
import selectors
import subprocess
import time
from calibrate_r1_gate import save, plot
from .objective import observe, rejection, evaluation


def run_trial(probe, contract_path, folder, state, out, experiment, target, until, stop):
    rows=[]; reason=None; terminal=None
    started=time.monotonic();last_plot=started;terminated=None
    child=None
    try:
        with (folder/"trajectory.jsonl").open("w") as raw, (folder/"stderr.log").open("w") as err:
            child=subprocess.Popen([str(probe),str(contract_path),str(until)],
                                   stdout=subprocess.PIPE,stderr=err,text=True,bufsize=1)
            state.update(child_pid=child.pid,active_trial=str(folder),progress={},wall_s=0.)
            save(out/"status.json",state)
            selector=selectors.DefaultSelector();selector.register(child.stdout,selectors.EVENT_READ)
            try:
                while True:
                    elapsed=time.monotonic()-started
                    if stop() and reason is None: reason="user_stop"
                    if elapsed>until*5+120 and reason is None: reason="wall_timeout_0.2x"
                    if reason and terminated is None and child.poll() is None:
                        child.terminate();terminated=time.monotonic()
                    if terminated is not None and time.monotonic()-terminated>20 and child.poll() is None:
                        child.kill()
                    if not selector.select(1.):
                        if child.poll() is not None: break
                        continue
                    line=child.stdout.readline()
                    if not line: break
                    raw.write(line);raw.flush()
                    row=json.loads(line)
                    if "batteries" not in row: terminal=row;continue
                    rows.append(row)
                    m=observe(rows,experiment)
                    state.update(progress=m,wall_s=elapsed)
                    if reason is None: reason=rejection(m,target)
                    state["active_rejection"]=reason
                    save(out/"status.json",state)
                    if time.monotonic()-last_plot>30:
                        plot(rows,experiment,out/"latest-comparison.png",
                             f"Joint Bayesian trial {folder.name} / fixed heater")
                        last_plot=time.monotonic()
            finally: selector.close()
            child.wait(timeout=25)
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try: child.wait(timeout=20)
            except subprocess.TimeoutExpired: child.kill();child.wait()
    m=observe(rows,experiment)
    completed=(child.returncode==0 and terminal is not None and
               terminal.get("status")=="completed" and not reason)
    status="completed" if completed else "pruned" if reason else "failed"
    if terminal and terminal.get("status") not in ("completed","interrupted"):
        status="failed"
    ev=evaluation(m,target,completed=completed,until=until,reason=reason)
    # Numerical/time-budget failures are not invented physical objectives.
    if status=="failed" or reason in ("user_stop","wall_timeout_0.2x"):
        ev["trainable"]=False
    if rows:
        plot(rows,experiment,folder/"comparison.png",
             f"Joint Bayesian {folder.name}: {status}; cascade not independently validated")
    return dict(status=status,reason=reason,metrics=m,evaluation=ev,
                solver_status=terminal,wall_s=time.monotonic()-started)
