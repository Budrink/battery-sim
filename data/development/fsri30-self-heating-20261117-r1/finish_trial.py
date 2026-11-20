"""Finish diagnostics after an explicitly launched candidate; never restart a solver."""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
name = sys.argv[1]
folder = ROOT / name
assert folder.parent == ROOT and folder.is_dir()
deadline = time.monotonic() + 1900
while time.monotonic() < deadline:
    result = json.loads((folder / 'result.json').read_text())
    if result['status'] not in ('prepared', 'running'):
        break
    time.sleep(10)
else:
    raise SystemExit('Run still active at audit deadline; no solver action taken')
if result['status'] != 'completed candidate':
    raise SystemExit('Incomplete run retained; no automatic restart or promotion')
with (folder / 'postrun-audit.log').open('x') as output:
    for script in ['first_two_report.py', 'qualification_audit.py', 'second_energy_audit.py']:
        subprocess.run([sys.executable, str(ROOT / script), name], check=True, stdout=output, stderr=subprocess.STDOUT)
fit = json.loads((folder / 'first-two-report.json').read_text())
numerics = json.loads((folder / 'qualification-audit.json').read_text())
summary = dict(trial=name, numerical_constraints_pass=numerics['accepted'],
    experimental_criteria_pass=fit['passes'], failed_experimental_criteria=fit['failed'],
    residual_temperatures_C={c:fit['measured'][c]['mean2180_2220_C'] for c in ['B10','B17']},
    scope='Completed candidate diagnostics only; no promotion or independent validation. Heater-off boundary still separate.')
(folder / 'postrun-assessment.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary), flush=True)
