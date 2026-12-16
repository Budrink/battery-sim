#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
while IFS= read -r name; do unset "$name"; done < <(compgen -v BATTERY_ || true)
export BATTERY_DESKTOP_ID=battery-sim-live-demo

demo_pack="examples/contracts/demos/demo-4x4-ev-module-immersion.json"
local_override="${HOME}/.config/tungar/live_demo_pack.path"
if [[ -f "$local_override" ]]; then
    candidate="$(head -n 1 "$local_override" | tr -d '\r')"
    if [[ -n "$candidate" && -f "$candidate" ]]; then
        demo_pack="$candidate"
    fi
fi

exec ./build/dev/battery_sim_viewer "$demo_pack" --lifecycle "$@"
