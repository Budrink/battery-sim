#!/usr/bin/env python3
"""One fresh CUDA material-isolation run with the existing early-stop policy."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import numpy as np
from calibrate_r1_gate import EXPERIMENT, save, sha
from calibration.history import load_rows
from calibration.lid_diagnostic import lid_variant, event_report
from calibration.objective import targets
from calibration.runtime import run_trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-trial', type=Path, required=True)
    parser.add_argument('--probe', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--lid-rate', type=float, default=0.)
    parser.add_argument('--until', type=float, default=2300.)
    args = parser.parse_args()
    baseline = args.baseline_trial.resolve()
    source = baseline/'contract.json'
    scene = lid_variant(json.loads(source.read_text()), args.lid_rate)
    root = args.output.resolve(); root.mkdir(exist_ok=False)
    trial = root/'trial-000'; trial.mkdir()
    shutil.copy2(args.probe, root/'probe')
    save(root/'source.json', json.loads(source.read_text()))
    save(trial/'contract.json', scene)
    exp = np.genfromtxt(EXPERIMENT, delimiter=',', names=True)
    state = dict(status='running', stage='diagnostic / isolated top-lid thermal damage',
                 pid=os.getpid(), trials=[], source=str(source),
                 source_sha256=sha(source), core_sha256=sha(root/'probe'),
                 experiment_sha256=sha(EXPERIMENT), targets=targets(exp),
                 calibrated=False, validation_passed=False,
                 parameters=dict(lid_thermal_damage_rate_per_s=args.lid_rate),
                 interpretation='Diagnostic material limit, NOT calibrated steel properties. Mechanical rupture remains active.',
                 fixed='R1/R2/R3, valve pressure/radius, heater, insulation law, gas routes and numerics')
    save(root/'status.json', state)
    stop = False
    def request_stop(*_):
        nonlocal stop
        stop = True
    signal.signal(signal.SIGTERM, request_stop); signal.signal(signal.SIGINT, request_stop)
    try:
        result = run_trial(root/'probe', trial/'contract.json', trial, state, root,
                           exp, state['targets'], args.until, lambda:stop)
        save(trial/'result.json', result)
        original = load_rows(baseline/'trajectory.jsonl')
        current = load_rows(trial/'trajectory.jsonl')
        report = {b:dict(baseline=event_report(original,b),diagnostic=event_report(current,b))
                  for b in ('B10','B17','B18')}
        save(root/'comparison-events.json', report)
        state.update(status='stopped' if stop else result['status'], active_trial=None,
                     child_pid=None, trials=[result], result=result)
        print(json.dumps(dict(status=state['status'], reason=result['reason'], report=report)), flush=True)
    except BaseException as error:
        state.update(status='failed',error=str(error),active_trial=None,child_pid=None)
        raise
    finally:
        save(root/'status.json', state)


if __name__ == '__main__':
    main()
