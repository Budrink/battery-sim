# Tungar Worker Contract (`job-v1`)

Authoritative process contract between the `.NET` orchestration backend (`Tungar.Api` + `WorkerHost`) and the isolated CUDA solver binary (`battery_sim_worker`, built from the `server` CMake preset without UI, calibration, or network access).

---

## 1. Process Invocation

```bash
# Execute a job (output directory MUST NOT exist)
battery_sim_worker /job/in/job.json --output /job/out

# Preflight validation only (no CUDA allocation, no output directory required)
battery_sim_worker /job/in/job.json --validate-only

# Export bundled battery preset catalog (with build_id)
battery_sim_worker --dump-catalog
```

- **Isolation**: `battery_sim_worker` is launched inside an ephemeral container (`--rm --gpus all --network=none --read-only`) with `/job/in` mounted read-only and `/job/out` writable.
- **Signals**: `SIGINT` / `SIGTERM` request cooperative cancellation at the next outer interval boundary (exit `130`). `SIGPIPE` is ignored.
- **Streams**:
  - `stdout`: newline-delimited JSON (`NDJSON`) lifecycle and progress events.
  - `stderr`: unstructured diagnostics only (never parsed by the backend).

---

## 2. Exit Codes

| Code | Status | Meaning |
|---:|---|---|
| `0` | `completed` / `valid` | Simulation finished (`duration_s` reached) or `--validate-only` passed. |
| `1` | `failed` | Internal solver, CUDA, or I/O error. |
| `2` | `invalid_request` | Schema error, path confinement violation, scenario error, preflight limit exceeded, unsupported `mode`, or incompatible checkpoint. |
| `3` | `rejected` | Output directory already exists (prevents silent overwrite). |
| `124` | `limit_reached` | Cooperative stop at `limits.wall_time_s` or `limits.max_steps`. |
| `130` | `cancelled` | Cooperative stop on `SIGINT` / `SIGTERM`. |

---

## 3. Input Envelope (`job.json`)

Strict allowlist: unknown fields are rejected with exit `2`.

```json
{
  "schema_version": 1,
  "job_id": "job-2026-0001",
  "attempt_id": "attempt-1",
  "mode": "full_3d",
  "scenario_path": "scenario.json",
  "run_configuration": {
    "environment_mesh_scale": 1,
    "isothermal_batteries": false
  },
  "observations": {
    "interval_s": 1.0
  },
  "recording": {
    "enabled": true,
    "interval_s": 1.0
  },
  "progress_interval_wall_s": 1.0,
  "checkpoint_interval_wall_s": 0.0,
  "save_final_checkpoint": false,
  "limits": {
    "wall_time_s": 1800.0,
    "max_steps": 0,
    "max_cells": 64,
    "max_duration_s": 7200.0,
    "max_grid_voxels": 500000
  }
}
```

### Field Rules
- `schema_version` *(required, integer)*: must be `1`.
- `job_id`, `attempt_id` *(required, string)*: regex `[A-Za-z0-9][A-Za-z0-9_.-]{0,127}`.
- `mode` *(optional, string, default `"full_3d"`)*:
  - `"full_3d"`: full 3D CUDA electro-thermal/runaway simulation.
  - `"mixed_lifecycle_to_3d"`: fast cycle-by-cycle aging using the same `native/core` degradation, resistance, and internal-short laws, automatically escalating into the full 3D CUDA solver (`Simulation`) whenever a cell triggers an internal short or enters thermal self-heating. During the 3D escalation window, the solver checks whether thermal equilibrium returns (`dT/dt <= 0` and cooling/relaxed); if temperature is still rising, the run is never reported safe (extends up to `max_runaway_window_s` / `limits`, or reports `unresolved_rising`).
  - Reserved: `"aging_reduced"`.
- `lifecycle` *(required when `mode == "mixed_lifecycle_to_3d"`, forbidden otherwise)*:
  - `max_cycles` *(required, integer >= 1)*: number of charge/discharge cycles to evaluate.
  - `charge_current_a` *(optional, >= 0, default from scenario or 1C)*, `discharge_current_a` *(optional, >= 0)*, `cycle_duration_s` *(optional, > 0, default `3600.0`)*, `ambient_temperature_k` *(optional, > 0, default scenario ambient)*, `heat_transfer_w_per_k` *(optional, > 0, default inferred from scenario boundaries/ambient)*.
  - `runaway_window_s` *(optional, > 0, default `600.0`)*: initial 3D CUDA escalation duration.
  - `max_runaway_window_s` *(optional, >= `runaway_window_s`, default `2400.0`)*: maximum extended 3D duration if temperature is still rising (`dT/dt > 0`) at the end of `runaway_window_s`.
  - `relaxation_hold_s` *(optional, > 0, default `30.0`)*: sustained period with `dT/dt <= 0` and no active runaway required to classify an escalated anomaly as relaxed to equilibrium (`relaxed_to_equilibrium`).
- `scenario_path` *(required, string)* and `restart_from` *(optional, string)*:
  - **Path confinement**: must be **relative** paths with no `..` traversal escaping the directory containing `job.json` (absolute paths and symlinks pointing outside the job directory are rejected with exit `2`).
- `run_configuration` *(optional)*: `environment_mesh_scale` (`1..8`, default `1`), `isothermal_batteries` (`bool`, default `false`).
- `observations.interval_s` *(optional, > 0, default `1.0`)*: physical-time cadence for `observations.ndjson`.
- `recording` *(optional)*:
  - `enabled` (`bool`, default `false`): when `true`, writes a lossless, random-access compressed archive (`trajectory.cbor.z` + `trajectory.index.json`) plus static 3D layout (`scene.json`).
  - `interval_s` (`> 0`, default `observations.interval_s`): physical-time cadence for compressed recording frames.
- `progress_interval_wall_s` *(optional, > 0, default `1.0`)*: wall-clock interval for `progress` events on `stdout`.
- `checkpoint_interval_wall_s` *(optional, >= 0, default `0.0`)*: periodic checkpoint cadence (`0` disables periodic checkpoints).
- `save_final_checkpoint` *(optional, bool, default `false`)*: set `true` only for long runs that require binary resume state (requires a checkpoint-qualified gas transport mode).
- `limits` *(optional, all `0` = unlimited)*:
  - Runtime limits: `wall_time_s`, `max_steps`.
  - **Preflight limits** (enforced during `validation` **before** CUDA allocation): `max_cells` (number of battery cells), `max_duration_s` (`scenario.settings.duration_s`), `max_grid_voxels` (total solid control volumes + gas compartments).

---

## 4. `stdout` Event Stream (`NDJSON`)

Every line includes `schema_version`, `job_id`, `attempt_id`, `sequence` (monotonic `0, 1, 2, ...`), `wall_s`, and `type`:

- `started`: `{ "type": "started", "status": "running", "build_id", "device", "started_at_s" }`
- `progress`: `{ "type": "progress", "status": "running", "time_s", "target_time_s", "steps", "max_temperature_k" }`
- `physical_event`: `{ "type": "physical_event", "time_s", "kind", "entity_id" }`
- `checkpoint`: `{ "type": "checkpoint", "time_s", "manifest": "checkpoint.json" }`
- `terminal`: final event (`status`: `completed` | `valid` | `limit_reached` | `cancelled` | `invalid_request` | `failed` | `rejected`, `exit_code`, and `result: "result.json"` when written).

---

## 5. Output Directory Artifacts (`/job/out`)

`result.json` is always published **last** via atomic rename. Consumers MUST treat `result.json` as authoritative.

| File | Always? | Format & Purpose |
|---|---|---|
| `result.json` | Yes | Authoritative terminal summary: `status`, `exit_code`, `build_id`, `time_s`, `steps`, `wall_s`, `runaway_order`, `max_temperature_k`, conservation residuals (`energy_balance_residual_j`, `chemical_balance_residual_j`), and `artifacts` map. |
| `provenance.json` | Yes | `build_id` (SHA-256 of core/run/job sources + flags), scenario checksum, physics contract. |
| `scene.json` | Yes | Static 3D geometry descriptor (`cells` with explicit `role`: `battery` \| `shell` \| `heater` \| `solid`, `gas_compartments`, `gas_channels`) for WebGL/Three.js rendering without re-compiling the scenario. |
| `observations.ndjson` | Yes | Per-interval summary snapshots for fast charts (`cells`, `gas_temperature_observations`). |
| `events.ndjson` | Yes | Physical events (`vent_opened`, `thermal_runaway`, etc.). |
| `trajectory.cbor.z` | If `recording.enabled` | Lossless zlib-compressed CBOR frame stream (per-cell thermal/electrical state, gas state, channel opening/flow). |
| `trajectory.index.json` | If `recording.enabled` | `{"format": "tungar-trajectory-v1", "codec": "cbor-zlib", "time_s": [...], "offsets": [0, ...]}` for HTTP `Range` random-access in the browser. |
| `checkpoint.json` + `checkpoint-*.bin` | If checkpointing / `save_final_checkpoint` | Binary solver state bound to exact `build_id` and `physics_contract`. |
