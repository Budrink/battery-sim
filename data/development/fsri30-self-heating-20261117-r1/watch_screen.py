"""Stop a fresh candidate on explicit gross shape errors; never change physics."""
import json,os,signal,sys,time
from pathlib import Path
root=Path(__file__).resolve().parent
trial=root/sys.argv[1]
limits=dict(B17_plateau_limit_C=215.,plateau_check_start_s=1900.,plateau_persistence_s=25.,B17_250_earliest_s=2114.370260928351,B17_400_latest_s=2169.3035743166747,
            B10_first_peak_min_C=650.,B10_first_peak_window_s=[1700.,1900.])
(trial/'early-screen-policy.json').write_text(json.dumps(limits,indent=2)+'\n')
hot_since=None
cross400=False
first_peak=None
while True:
 a=json.loads((trial/'result.json').read_text())
 if a['status']!='running':break
 t=a.get('time_s',0);temp=a.get('shell_B17_C',25);pid=a.get('pid');reason=None
 if 1700<=t<=1900:
  first_peak=max(first_peak if first_peak is not None else -273.15,a.get('shell_B10_C',25))
 if t>1900 and first_peak is not None and first_peak<limits['B10_first_peak_min_C']:
  # Polling is only an early screen. Final reports use every raw sample.
  # Confirm a weak sampled peak against the full prefix before stopping.
  raw_peak=-273.15
  for line in (trial/'trajectory.jsonl').open():
   try:row=json.loads(line)
   except json.JSONDecodeError:break
   if 'shells_c' in row and 1700<=row['time_s']<=1900:raw_peak=max(raw_peak,row['shells_c']['B10:case:+x'])
  first_peak=raw_peak
  if raw_peak<limits['B10_first_peak_min_C']:reason='B10 first peak below650C after full first-pulse window: reject grossly weak pulse; acceptance still750C.'
 if temp>=400:cross400=True
 if t>=limits['plateau_check_start_s'] and t<limits['B17_250_earliest_s'] and temp>limits['B17_plateau_limit_C']:
  if hot_since is None:hot_since=t
 else:hot_since=None
 if hot_since is not None and t-hot_since>=limits['plateau_persistence_s']:reason='B17 shell sustained above215C before expected second front: reject overheated plateau.'
 if temp>=250 and t<limits['B17_250_earliest_s']:reason='B17 shell crosses250C more than20s early: reject premature second front.'
 if t>limits['B17_400_latest_s'] and not cross400:reason='B17 shell has not crossed400C within30s after reference: reject delayed/broad second front.'
 if reason:
  cmd=Path('/proc')/str(pid)/'cmdline'
  expected=str((trial/'contract.json').resolve()).encode()
  if not pid or not cmd.exists() or expected not in cmd.read_bytes().split(b'\0'):raise RuntimeError('PID/contract mismatch; refusing to signal')
  (trial/'stop-reason.json').write_text(json.dumps(dict(reason=reason,time_s=t,shell_B17_C=temp,scope='Operational early rejection only; passing does not qualify a candidate.'),indent=2)+'\n')
  os.kill(pid,signal.SIGINT);print(reason,flush=True);break
 time.sleep(2)
