# Live calibration monitor

## Current calibration runs (JSONL)

Build and open the separate read-only desktop monitor:

```sh
cmake --build build/release-native --target battery_sim_calibration_monitor -j 4
build/release-native/battery_sim_calibration_monitor data/calibration/fsri30-heater-only-20261114-r1
```

The monitor reads the controller's `status.json`, the selected trial's
`trajectory.jsonl` and `result.json`. No change to the solver or calibration
writer is needed. `Follow active trial` switches to the next trial automatically;
when stopped, it selects `best.json` if available, otherwise the latest trial.
The trial dropdown lets you inspect previous results. A stopped search is explicitly
labelled; opening or closing this window does not start/stop a simulation.

The default experimental source is the repository's FSRI30 CSV. Override it with
a second argument (`time_s,T1_c,...,T9_c`, Celsius). Temperatures are shown without
time shifts. The model defaults to each cell's **+x shell**, not contents mean;
the checkbox switches to the observed contents temperature. B10/T5 is a working
sensor proxy, not a verified thermocouple location. Other TC locations remain uncertain.

Controls:

- `Curves and trial parameters`: choose experimental channels and model batteries.
- `Time range`: whole experiment, warmup, burst, or calculated prefix. Pan/zoom
  with the mouse; `Reset plot` restores the selected range.
- `Power diagnostics`: actual heater power and total R2 power, in watts.
- The error plot always uses B10 shell minus T5, independently of the contents switch.
  Its warmup summary is a sample RMSE/max on 600..1500 s (or `score_start_s` from
  status), not a full cascade qualification. Early heater warmup remains visible.

JSONL is read incrementally once per second; a partially written final line is
retried on the next poll. Display refresh is capped near 10 Hz. The viewer does
not access CUDA, write experimental contracts, or synchronize the solver.
The data adapter is separate from ImGui and tested by `calibration_monitor_data`.

## Joint Bayesian calibration

The current runner is `scripts/calibrate_fsri30_joint.py`. Its modules in
`scripts/calibration/` separate parameter mapping/compatibility (`model.py`),
experimental objectives (`objective.py`), saved evidence (`history.py`), GP
proposal (`proposal.py`) and the supervised native run (`runtime.py`). The
Matérn Gaussian process and expected improvement reuse `bounded_bayes.py`.

```sh
python3 scripts/calibrate_fsri30_joint.py \
  --source data/calibration/fsri30-heater-only-20261114-r1/established-warmup/candidate-contract.json \
  --output data/calibration/NEW_SEARCH --max-trials 24 \
  --history data/calibration/fsri30-steel-vent-20261114-r2
build/release-native/battery_sim_calibration_monitor data/calibration/NEW_SEARCH
```

Search bounds are diagnostic assumptions, not measured confidence intervals:

| Parameter | Range |
| --- | --- |
| Valve differential pressure | 20–1000 kPa |
| Valve radius (area = pi r²) | 0.4–2 mm |
| R1 reference rate multiplier | 0.25–100 |
| R2 reference rate multiplier | 0.1–100 |
| R3 reference rate multiplier | 0.1–10 |
| R3 activation energy | 40–120 kJ/mol |
| Fraction of R2 energy retained as gas fuel | 0.2–0.8 |
| Volatile fuel chemical energy | 2–8 MJ/kg |

The heater, R1/R2 activation energies, total R2 chemical potential, heat capacities,
geometry, numerical settings and oxygen-consumption law stay fixed. Increasing
the gas-fuel fraction redistributes existing R2 chemical energy; it does not add
free heat. Volatile fuel energy is recorded consistently in the initial liquid
chemical inventory and gas/vapor model. Native mass/energy/oxygen checks stay on.

Compatible history must match core hash, experiment hash and all fixed physical
parameters. `history-audit.json` explains each admission/rejection. Partial runs
do not get fabricated event times or cooling tails. Separate GPs use known vent,
primary, secondary and warmup constraints; until a complete feasible result
exists, acquisition explores feasibility. Then it uses constrained expected
improvement, with bounded local search and retained global exploration. GP
uncertainty is not experimental or physical confidence.

Each `proposal.json` records acquisition and parameters before launching the
fresh simulation. `best-progress.json` is ONLY a least-violating diagnostic.
`best.json` / `best-contract.json` require a full 3000 s run passing both event
timing screens; even those are candidates, not independent validation. The
secondary T4/B17/B18 comparison remains a proxy, not a verified sensor mapping.
SIGTERM to the controller saves the active prefix; `--resume` continues a stopped
or budget-exhausted search without overwriting trials. Numerical failures stop
for review instead of becoming apparently bad physical parameter observations.

## Archived snapshot-format runs (legacy details)

The native Dear ImGui/ImPlot monitor reads the `status.json`, `experiment.json`
and `live.json` files in one calibration run directory. The calibration runner
publishes compact atomic snapshots; the viewer never drives the simulation.
Experiment channels and model cells are separate selectable curves: TC-to-cell
mapping is not known. Temperatures are Celsius, without time alignment or shifts.

After building `battery_sim_calibration_monitor`, launch it with a run directory:

```sh
build/ui/battery_sim_calibration_monitor data/development/RUN_DIRECTORY
```

The warmup and cascade prefixes are concatenated at their real checkpoint time.
The displayed cascade speed is for the post-checkpoint segment, not the entire
run. The viewer rereads data every two seconds; new points appear when the
simulation emits its next intermediate snapshot.
Older runs do not automatically contain these live snapshots.

The current 2026-10-27 diagnostic starts from the 0.2x R2 seed, a 0.25 mm
metal contact strip, original gas flow resistance, 3x gas mixing and 1.5x R3
rate. Gas mixing exchanges species as well as heat. These are unmeasured
fixture hypotheses, not calibrated material laws or independent validation.
