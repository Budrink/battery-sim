#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export BATTERY_DESKTOP_ID=battery-sim-laboratory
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
exec ./run_viewer.sh examples/contracts/fsri30-selfheat-first-two-031.json "$@"
