"""Run one offline job, logging host memory and stopping before host pressure.

Use inside a systemd cgroup with MemoryMax and MemorySwapMax: this guard is
additional protection, not a replacement for the kernel memory limit.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def available_bytes():
    values = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
    return int(values['MemAvailable'].split()[0]) * 1024


def run(command, output, reserve_bytes=2 * 1024**3):
    output.mkdir(parents=True, exist_ok=True)
    lock_path = Path('data/development/.offline-calibration.lock')
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if available_bytes() < reserve_bytes + 1024**3:
            raise RuntimeError('Insufficient host headroom to start offline calibration')
        started = time.monotonic()
        reason = 'completed'
        child = None
        try:
            with (output / 'console.log').open('w') as console, (output / 'memory.jsonl').open('w') as log:
                child = subprocess.Popen(command, stdout=console, stderr=subprocess.STDOUT, start_new_session=True)
                while child.poll() is None:
                    available = available_bytes()
                    log.write(json.dumps(dict(elapsed_s=time.monotonic()-started, available_bytes=available))+'\n')
                    log.flush()
                    if available < reserve_bytes:
                        reason = 'stopped: host memory reserve reached; prefix preserved'
                        break
                    time.sleep(5)
        finally:
            if child is not None and child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            if child is not None and child.returncode and reason=='completed':
                reason='child failed; prefix preserved'
            (output / 'resource-result.json').write_text(json.dumps(dict(
                reason=reason, returncode=child.returncode if child else None,
                wall_s=time.monotonic()-started, reserve_bytes=reserve_bytes), indent=2)+'\n')
        if child.returncode:
            raise subprocess.CalledProcessError(child.returncode, command)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command_json', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run(json.loads(args.command_json.read_text()), args.output)
