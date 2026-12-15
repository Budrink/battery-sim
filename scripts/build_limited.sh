#!/usr/bin/env bash
# One serialized local build, hard memory/CPU limits and a host memory reserve.
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
build_dir="${BATTERY_BUILD_DIR:-$repo_dir/build/dev}"
if [[ ! -d "$build_dir" ]]; then
    echo "Build directory missing: $build_dir" >&2
    exit 1
fi
for arg in "$@"; do
    case "$arg" in
        -j*|--jobs*) echo 'Parallelism is fixed at -j1 by build_limited.sh' >&2; exit 2 ;;
    esac
done
# Fail closed: no unrestricted fallback if the user systemd manager is absent.
resource_log="$repo_dir/data/development/build-resources-$(date +%s)-$$.jsonl"
exec "$repo_dir/scripts/performance/run_guarded.sh" "$resource_log" \
    ninja -C "$build_dir" -j1 "$@"
