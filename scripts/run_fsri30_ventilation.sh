#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# User-selected059 materials; explicit prescribed-flow presentation fixture.
while IFS= read -r name; do unset "$name"; done < <(compgen -v BATTERY_ || true)
export BATTERY_DESKTOP_ID=battery-sim-fsri30-ventilation
export BATTERY_GAS_REGION_MECHANICAL_ONLY=1
export BATTERY_GAS_REGION_FINITE_STAGES=1
export BATTERY_GAS_REGION_MIXING=deferred
export BATTERY_GAS_REGION_ACCESS=centre_paths
export BATTERY_GAS_REGION_SIZE=2
export BATTERY_GAS_REGION_ADAPTIVE=1
export BATTERY_GAS_FREE_METHOD=parcel
export BATTERY_GAS_FREE_SWEEPS=1
export BATTERY_GAS_FREE_EXPOSURE_S=0.0005
export BATTERY_GAS_FREE_QUIET=1
export BATTERY_GAS_CUDA_BLOCKS=32
export BATTERY_GAS_CUDA_THREADS=64
export BATTERY_FORCED_VENTILATION_CONFIG="$PWD/examples/contracts/fsri30-selfheat-059-forced-flow-40mm.json"
exec ./data/development/fsri30-forced-flow-20261118-r1/battery_sim_viewer "$BATTERY_FORCED_VENTILATION_CONFIG" "$@"
