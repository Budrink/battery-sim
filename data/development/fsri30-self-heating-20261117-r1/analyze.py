"""Power, finite-stock and early-vent audit in unshifted physical time."""
import json
from pathlib import Path
import sys
import numpy as np

root = Path(__file__).resolve().parent
repo = root.parents[2]
sys.path.insert(0, str(repo / 'scripts'))
from fsri30_data import load
sys.path.insert(0,str(repo/'data/development/fsri30-hybrid-calibration-20261116-r1'))
from pulse_shape import evaluate as first_spike

def read(path):
    stat=path.stat()
    stamp=[stat.st_size,stat.st_mtime_ns]
    cache=path.parent/'analysis-cache.json'
    if cache.exists():
        data=json.loads(cache.read_text())
        if data['stamp']==stamp:return data['rows']
    rows = []
    with path.open() as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                break  # An active writer may not yet have published a full line.
            if 'batteries' in row:
                # Derived analysis cache only. Preserve all raw native telemetry.
                row.pop('heat_paths',None);row.pop('gas_path_audit',None);row.pop('valve_pixels',None)
                row['batteries']={k:row['batteries'][k] for k in ('B10','B17')}
                row['venting']={'B10:case:+z':row['venting']['B10:case:+z']}
                row['shells_c']={k:row['shells_c'][k] for k in ('B10:case:+x','B17:case:+x')}
                rows.append(row)
    # Never write into the archived076 directory.
    if path.parent.parent==root:
        cache.write_text(json.dumps({'stamp':stamp,'rows':rows})+'\n')
    return rows

def brief(row):
    b = row['batteries']['B10']
    return dict(time_s=row['time_s'], shell_C=row['shells_c']['B10:case:+x'],
                contents_C=b['c'], R2_W=b['R2_w'], R2_J=b['R2_j'], ISC_J=b['internal_short_j'],
                charge_J=b['charge_j'], heater=row['heaters']['fsri-film-ramp'],
                vent=row['venting']['B10:case:+z'], liquid_kg=b['liquid_kg'])

def summarize(rows):
    if not rows:
        return {}
    def first(predicate):
        return next((brief(r) for r in rows if predicate(r)), None)
    cutoff = first(lambda r: r['heaters']['fsri-film-ramp']['cutoff_s'] >= 0)
    before_isc = [r for r in rows if r['batteries']['B10']['internal_short_j'] < 1e-6]
    after_cut = [r for r in before_isc if cutoff and r['time_s'] >= cutoff['time_s']]
    return dict(end=brief(rows[-1]),
        first_vent=first(lambda r: r['venting']['B10:case:+z']['open_area_m2'] > 1e-12),
        first_ISC=first(lambda r: r['batteries']['B10']['internal_short_j'] > 1e-6),
        first_R2_1W=first(lambda r: r['batteries']['B10']['R2_w'] >= 1),
        first_shell_400C=first(lambda r: r['shells_c']['B10:case:+x'] >= 400),
        cutoff=cutoff, last_pre_ISC=brief(before_isc[-1]) if before_isc else None,
        last_post_cut_pre_ISC=brief(after_cut[-1]) if after_cut else None,
        maximum_absolute_ledgers={k:max(abs(r[k]) for r in rows) for k in
            ['thermal_residual_j','chemical_residual_j','mass_residual_kg','oxygen_residual_kg']})

def metrics(t, a, b):
    def cross(y,level=400):
        for i in range(1,len(t)):
            if t[i]>=1600 and y[i-1]<level<=y[i]:
                return float(t[i-1]+(t[i]-t[i-1])*(level-y[i-1])/(y[i]-y[i-1]))
        return None
    def mean(y,lo,hi):
        if t[-1]<hi: return None
        grid=np.r_[lo,t[(t>lo)&(t<hi)],hi]
        return float(np.trapz(np.interp(grid,t,y),grid)/(hi-lo))
    return dict(B10_front400_s=cross(a), B17_front400_s=cross(b),
        B17_front250_s=cross(b,250),B17_front300_s=cross(b,300),
        B17_rise250_400_s=(cross(b)-cross(b,250)) if cross(b) is not None and cross(b,250) is not None else None,
        B10_at1790_C=float(np.interp(1790,t,a)) if t[-1]>=1790 else None,
        B10_tail1950_2100_C=mean(a,1950,2100),B17_plateau1900_2100_C=mean(b,1900,2100),
        B17_plateau1900_2050_C=mean(b,1900,2050))

def rise_width(t,y):
    t=np.asarray(t);y=np.asarray(y)
    if t[-1]<1900:return None
    indices=np.flatnonzero((t>=1700)&(t<=1900))
    peak=indices[np.argmax(y[indices])];base=float(np.interp(1700,t,y))
    amplitude=y[peak]-base;crossings=[]
    for f in [.1,.9]:
        level=base+f*amplitude
        found=None
        for i in indices[indices<=peak]:
            if i>0 and y[i-1]<level<=y[i]:
                found=float(t[i-1]+(t[i]-t[i-1])*(level-y[i-1])/(y[i]-y[i-1]));break
        if found is None:return None
        crossings.append(found)
    return dict(rise10_s=crossings[0],rise90_s=crossings[1],rise10_90_s=crossings[1]-crossings[0])

def source_window(rows, lo, hi):
    """Mean powers from cumulative source ledgers, not sampled peak heights."""
    t=np.array([r['time_s'] for r in rows])
    if t[0]>lo or t[-1]<hi:return None
    result={}
    for cell in ['B10','B17']:
        result[cell]={}
        for source in ['R2_j','internal_short_j']:
            energy=np.array([r['batteries'][cell][source] for r in rows])
            result[cell][source.replace('_j','_mean_W')]=float(
                (np.interp(hi,t,energy)-np.interp(lo,t,energy))/(hi-lo))
    result['window_s']=[lo,hi]
    result['maximum_sampled_heater_W']=max(r['heaters']['fsri-film-ramp']['power_w']
        for r in rows if lo<=r['time_s']<=hi)
    return result

paths = {'076': repo / 'data/development/fsri30-hybrid-calibration-20261116-r1/trial-076-radial-gas-partition/trajectory.jsonl'}
paths.update({p.parent.name:p for p in root.glob('trial-*/trajectory.jsonl')})
trajectories = {name:read(path) for name,path in paths.items()}
report = {name:summarize(rows) for name,rows in trajectories.items()}
exp,manifest = load()
reference=metrics(exp['time_s'],exp['T5_k']-273.15,exp['T4_k']-273.15)
reference_rise=rise_width(exp['time_s'],exp['T5_k']-273.15)
for name, rows in trajectories.items():
    if not rows: continue
    t=np.array([r['time_s'] for r in rows])
    m=metrics(t,np.array([r['shells_c']['B10:case:+x'] for r in rows]),
        np.array([r['shells_c']['B17:case:+x'] for r in rows]))
    report[name]['shape_metrics']=m
    report[name]['B17_mechanism_times_s']={key:next((r['time_s'] for r in rows
        if r['batteries']['B17'][source]>=level),None) for key,source,level in
        [('R2_10W','R2_w',10),('R2_100W','R2_w',100),('first_ISC','internal_short_j',1e-6)]}
    report[name]['source_windows']=[source_window(rows,lo,hi) for lo,hi in
        [(1800,1900),(1900,2100)]]
    report[name]['first_spike_shape']=first_spike(t,[r['shells_c']['B10:case:+x'] for r in rows])
    width=rise_width(t,[r['shells_c']['B10:case:+x'] for r in rows])
    report[name]['first_rise_shape']=width
    report[name]['first_rise_screen']={'complete':width is not None,
        'limit_s':max(25.,1.5*reference_rise['rise10_90_s']),
        'passes':width is not None and width['rise10_90_s']<=max(25.,1.5*reference_rise['rise10_90_s']),
        'scope':'Operational rise-width check; combines with relaxation and peak/front times. Not validation.'}
    report[name]['offsets_vs_experiment']={k:v-reference[k] if v is not None and reference[k] is not None else None for k,v in m.items()}
report['experiment']={'metrics':reference,'first_rise_shape':reference_rise,'csv_sha256':manifest['csv_sha256'],'mapping_confirmed':False}
(root / 'mechanism-report.json').write_text(json.dumps(report,indent=2)+'\n')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes = plt.subplots(4,1,figsize=(12,12),sharex=True)
axes[0].plot(exp['time_s'],exp['T5_k']-273.15,label='Experiment T5',color='black',lw=1)
axes[1].plot(exp['time_s'],exp['T4_k']-273.15,label='Experiment T4',color='black',lw=1)
for name,rows in trajectories.items():
    selected = sys.argv[1] if len(sys.argv)>1 else max(k for k in trajectories if k!='076')
    if name not in ('076',selected): continue
    if not rows: continue
    t=np.array([r['time_s'] for r in rows])
    axes[0].plot(t,[r['shells_c']['B10:case:+x'] for r in rows],label=name+' B10 shell')
    axes[1].plot(t,[r['shells_c']['B17:case:+x'] for r in rows],label=name+' B17 shell')
    axes[2].plot(t,[r['batteries']['B10']['R2_w'] for r in rows],label=name+' B10 R2')
    axes[2].plot(t,[r['heaters']['fsri-film-ramp']['power_w'] for r in rows],ls='--',label=name+' heater')
    axes[3].plot(t,[r['venting']['B10:case:+z']['open_area_m2']*1e6 for r in rows],label=name+' opening')
for ax in axes:
    ax.grid(alpha=.3);ax.legend(fontsize=7,loc='upper left');ax.set_xlim(1200,2250)
axes[0].set_ylabel('B10 / T5, C');axes[1].set_ylabel('B17 / T4, C')
axes[2].set_ylabel('Power, W');axes[2].set_yscale('symlog',linthresh=.01)
axes[3].set_ylabel('Top opening, mm2');axes[3].set_xlabel('Original physical time, s')
axes[3].set_yscale('symlog',linthresh=.001)
fig.suptitle('Self-heating / early vent mechanism candidates; no validation claim')
fig.tight_layout();fig.savefig(root/'mechanism.png',dpi=150);plt.close(fig)
print(json.dumps({name:{k:r.get(k) for k in ['first_vent','first_R2_1W','cutoff','first_ISC','first_shell_400C']} for name,r in report.items()},indent=2))
