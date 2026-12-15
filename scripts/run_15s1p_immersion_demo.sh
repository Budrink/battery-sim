#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
while IFS= read -r name; do unset "$name"; done < <(compgen -v BATTERY_ || true)
export BATTERY_DESKTOP_ID=battery-sim-15s1p-immersion
exec ./build/dev/battery_sim_viewer \
    examples/contracts/demos/pack-15s1p-lfp-314ah-immersion.json \
    --lifecycle "$@"
