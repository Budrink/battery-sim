#!/usr/bin/env bash
# One bounded heavy build/test. Logs and output must use fresh paths.
set -euo pipefail
if (( $# < 2 )); then
    echo 'Usage: run_guarded.sh RESOURCE_LOG COMMAND [ARGS...]' >&2
    exit 2
fi
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
resource_log="$1"
shift
unit_name="battery-heavy-$(date +%s)-$$"
runtime_limit="${BATTERY_JOB_RUNTIME_SEC:-1800}"
if [[ "$runtime_limit" != infinity && ! "$runtime_limit" =~ ^[1-9][0-9]*$ ]]; then
    echo 'BATTERY_JOB_RUNTIME_SEC must be a positive number of seconds or infinity' >&2
    exit 2
fi
systemd-run --user --unit="$unit_name" \
    --property="WorkingDirectory=$repo_dir" \
    --property=MemoryHigh=4G --property=MemoryMax=4G \
    --property=MemorySwapMax=0 --property=CPUQuota=100% \
    --property=Nice=10 --property=IOSchedulingClass=idle \
    --property=TasksMax=64 --property="RuntimeMaxSec=$runtime_limit" \
    python3 scripts/performance/resource_guard.py --log "$resource_log" -- "$@"
printf 'Monitor: systemctl --user status %s\n' "$unit_name"
printf 'Output: journalctl --user -u %s --no-pager\n' "$unit_name"
