"""Fresh CUDA mechanism candidate; never overwrite an existing trajectory."""
import json
import hashlib
import os
from pathlib import Path
import signal
import subprocess
import sys

root = Path(__file__).resolve().parent
trial = root / sys.argv[1]
plan = json.loads((root / 'plan.json').read_text())
meta = json.loads((trial / 'result.json').read_text())
assert meta['status'] == 'prepared'
env = {k: v for k, v in os.environ.items() if not k.startswith('BATTERY_')}
env.update(plan['runtime_environment'])
env.update(meta.get('runtime_environment_overrides', {}))
probe = Path(meta.get('probe_executable', root / 'probe')).resolve()
expected = meta.get('probe_sha256', plan.get('probe_sha256'))
actual = hashlib.sha256(probe.read_bytes()).hexdigest()
if expected != actual:
    raise RuntimeError('Probe provenance mismatch; refusing a silent core change')
meta['probe_sha256'] = actual
cmd = [str(probe), str(trial / 'contract.json'), str(meta.get('end_s',plan['end_s'])), '--heat-paths']
meta.update(status='running', command=cmd)
def save():
    destinations = [(trial / 'result.json', meta)]
    if meta.get('publish_monitor', True):
        destinations.append((root / 'status.json',
        {'status': meta['status'], 'stage': meta.get('stage', 'Fresh first-two-event calibration; candidate, physical time'),
         'active_trial': str(trial), 'reason': meta.get('reason', '')}))
    for path, value in destinations:
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(value, indent=2) + '\n')
        temp.replace(path)

stop_sent = False
with (trial / 'trajectory.jsonl').open('x') as out, (trial / 'stderr.log').open('x') as err:
    child = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1)
    meta['pid'] = child.pid
    save()
    try:
        for line in child.stdout:
            out.write(line)
            out.flush()
            row = json.loads(line)
            if 'batteries' not in row:
                continue
            meta.update(time_s=row['time_s'], wall_s=row['wall_s'], heaters=row['heaters'],
                        B10=row['batteries']['B10'], B17=row['batteries']['B17'],
                        shell_B10_C=row['shells_c']['B10:case:+x'], shell_B17_C=row['shells_c']['B17:case:+x'])
            # Preserve an obviously mistimed prefix; do not waste a full cascade.
            if not stop_sent and meta['shell_B10_C'] > 400 and row['time_s'] < 1663:
                meta['reason'] = 'First front >100 s too early; mechanism prefix retained'
                child.send_signal(signal.SIGINT)
                stop_sent = True
            save()
        rc = child.wait()
    except BaseException:
        child.send_signal(signal.SIGINT)
        child.wait()
        raise
meta.update(status='completed candidate' if rc == 0 else 'rejected early' if stop_sent else 'stopped' if rc == 2 else 'failed',
            returncode=rc, pid=None)
save()
print(json.dumps({k: meta.get(k) for k in ['status', 'time_s', 'wall_s', 'reason']}), flush=True)
