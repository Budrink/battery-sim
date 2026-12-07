#!/usr/bin/env bash
# Memory-safe local build for ~16 GiB hosts.
# Forces ninja -j1 and optionally wraps in a systemd scope with MemoryMax.
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
build_dir="${BATTERY_BUILD_DIR:-$repo_dir/build/dev}"
mem_max="${BATTERY_BUILD_MEMORY_MAX:-4G}"
mem_high="${BATTERY_BUILD_MEMORY_HIGH:-3600M}"
swap_max="${BATTERY_BUILD_MEMORY_SWAP_MAX:-0}"

export CMAKE_BUILD_PARALLEL_LEVEL=1
export MAKEFLAGS='-j1'
export MAX_JOBS=1
export NINJA_STATUS='[%f/%t] '

if [[ ! -d "$build_dir" ]]; then
    echo "Build directory missing: $build_dir" >&2
    exit 1
fi

cmd=(ninja -C "$build_dir" -j1 "$@")

if command -v systemd-run >/dev/null 2>&1; then
    unit="battery-build-$$"
    echo "Limited build: -j1, MemoryMax=$mem_max, MemoryHigh=$mem_high, MemorySwapMax=$swap_max"
    exec systemd-run --user --scope --unit="$unit" \
        -p "MemoryMax=$mem_max" \
        -p "MemoryHigh=$mem_high" \
        -p "MemorySwapMax=$swap_max" \
        -p TasksMax=64 \
        nice -n 10 "${cmd[@]}"
fi

echo "Limited build: -j1 (systemd-run unavailable; no cgroup MemoryMax)"
exec "${cmd[@]}"
