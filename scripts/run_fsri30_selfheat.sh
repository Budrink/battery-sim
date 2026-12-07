#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# Current-core FSRI migration: fresh validation is tracked separately. The
# archived selected059 trajectory remains available via the archived launcher.
while IFS= read -r name; do unset "$name"; done < <(compgen -v BATTERY_ || true)
export BATTERY_DESKTOP_ID=battery-sim-laboratory
exec ./build/dev/battery_sim_viewer examples/contracts/fsri30-selfheat-059-global-v2.json "$@"
