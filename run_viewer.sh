#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
scenario="${1:-$repo_dir/examples/reaction-chain-demo.json}"
if (($#)); then shift; fi

# Use the native Release preset (also available in VS Code); never launch an old binary
# when configuration or compilation fails. An unchanged build is a quick no-op.
cd -- "$repo_dir"
log_dir="${XDG_STATE_HOME:-$HOME/.local/state}/battery-sim"
mkdir -p -- "$log_dir"
build_log="$log_dir/viewer-build.log"
printf 'Checking current viewer build; log: %s\n' "$build_log"
if ! (
  # Prevent overlapping desktop launches from running Ninja in the same tree.
  flock 9
  # Serialize with guarded calibration/performance jobs as well as other viewers.
  if [[ ${BATTERY_RESOURCE_GUARDED:-0} != 1 ]]; then flock 8; fi
  cmake --preset release-native && cmake --build build/release-native --target battery_sim_viewer -j 1
) 8>/tmp/battery-sim-heavy-job.lock 9>"$log_dir/viewer-build.lock" >"$build_log" 2>&1; then
  printf 'BatterySim build failed. See %s\n' "$build_log" >&2
  if command -v notify-send >/dev/null; then
    notify-send --urgency=critical BatterySim "Build failed. See $build_log" || true
  fi
  exit 1
fi
exec "$repo_dir/build/release-native/battery_sim_viewer" "$scenario" "$@"
