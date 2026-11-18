#!/usr/bin/env python3
"""Run one heavy job; record resources and stop it before host memory exhaustion.

Use inside a systemd service with MemoryMax, MemorySwapMax=0 and CPUQuota.
The lock serializes guarded builds and tests across service invocations.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def memory():
    return {k: int(v.split()[0]) * 1024 for k, v in
            (line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())}


def cgroup_usage():
    for line in Path('/proc/self/cgroup').read_text().splitlines():
        if line.startswith('0::'):
            root = Path('/sys/fs/cgroup') / line[3:].lstrip('/')
            result = {}
            for name in ('memory.current', 'memory.peak', 'memory.swap.current', 'memory.max', 'memory.swap.max', 'memory.events', 'cpu.stat'):
                p = root / name
                if p.exists():
                    result[name] = p.read_text().strip()
            return result
    return {}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--log', required=True)
    p.add_argument('--min-available-gib', type=float, default=4)
    p.add_argument('command', nargs=argparse.REMAINDER)
    args = p.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        p.error('command required')
    limits = cgroup_usage()
    if limits.get('memory.max', 'max') == 'max' or int(limits['memory.max']) > 6 * 2**30 or limits.get('memory.swap.max') != '0':
        p.error('run via run_guarded.sh: requires MemoryMax <= 6 GiB and MemorySwapMax=0')
    with open('/tmp/battery-sim-heavy-job.lock', 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        log_path = Path(args.log)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open('x') as log:
            env = os.environ.copy()
            env.update(CMAKE_BUILD_PARALLEL_LEVEL='1', MAKEFLAGS='-j1', MAX_JOBS='1', BATTERY_RESOURCE_GUARDED='1')
            child = subprocess.Popen(command, env=env, start_new_session=True)
            stop = [None]
            def request_stop(signum, _frame):
                stop[0] = f'signal {signum}'
            signal.signal(signal.SIGTERM, request_stop)
            signal.signal(signal.SIGINT, request_stop)
            while True:
                m = memory()
                pressure = Path('/proc/pressure/memory').read_text().strip()
                row = dict(time=time.time(), pid=child.pid,
                           available_bytes=m['MemAvailable'], swap_used_bytes=m['SwapTotal']-m['SwapFree'],
                           pressure=pressure, load=os.getloadavg(), cgroup=cgroup_usage())
                if m['MemAvailable'] < args.min_available_gib * 2**30:
                    stop[0] = 'host available memory below safety reserve'
                if stop[0] and child.poll() is None:
                    row['stopped'] = stop[0]
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait()
                row['returncode'] = child.poll()
                log.write(json.dumps(row) + '\n')
                log.flush()
                if row['returncode'] is not None:
                    return 125 if stop[0] else row['returncode']
                time.sleep(2)


if __name__ == '__main__':
    raise SystemExit(main())
