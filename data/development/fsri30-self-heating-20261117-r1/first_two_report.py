"""Explicit first-two-event acceptance, unshifted data and finite-energy checks.

Operational calibration tolerances; sensor mapping remains a working hypothesis.
No requirement on subsequent waves. No fit transforms or temperature rescaling.
"""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2] / 'scripts'))
from fsri30_data import load

experiment, manifest = load()
et = experiment['time_s']
ey = [experiment['T5_k']-273.15, experiment['T4_k']-273.15]

def extract(t, y):
    t, y = np.asarray(t), np.asarray(y)
    def mean(lo, hi):
        if t[-1] < hi:
            return None
        ts = np.r_[lo,t[(t>lo)&(t<hi)],hi]
        return float(np.trapz(np.interp(ts,t,y),ts)/(hi-lo))
    def cross(level, lo, hi):
        for i in range(1,len(t)):
            if lo<=t[i]<=hi and y[i-1]<level<=y[i]:
                return float(t[i-1]+(t[i]-t[i-1])*(level-y[i-1])/(y[i]-y[i-1]))
        return None
    peaks=[]
    for lo,hi in [(1700,1900),(2100,2220)]:
        ids=np.flatnonzero((t>=lo)&(t<=hi))
        if not len(ids) or t[-1]<hi:
            peaks.append(None);continue
        i=ids[np.argmax(y[ids])]
        # Measure the second rise from the plateau, including premature
        # chemical shoulders before2100; otherwise they disappear from width.
        rise_start=2000 if lo==2100 else lo
        base=float(np.interp(rise_start,t,y))
        a=cross(base+.1*(y[i]-base),rise_start,t[i])
        b=cross(base+.9*(y[i]-base),rise_start,t[i])
        d10=float(y[i]-np.interp(t[i]+10,t,y)) if t[-1]>=t[i]+10 else None
        d60=float(y[i]-np.interp(t[i]+60,t,y)) if t[-1]>=t[i]+60 else None
        peaks.append(dict(time_s=float(t[i]),temperature_C=float(y[i]),
                          rise10_90_s=b-a if a is not None and b is not None else None,
                          drop10_K=d10,drop60_K=d60,
                          drop10_fraction=d10/d60 if d10 is not None and d60 is not None and d60>0 else None))
    return dict(peaks=peaks,front400_first_s=cross(400,1700,1900),
                front400_second_s=cross(400,1900,2220),
                front250_second_s=cross(250,1900,2220),
                mean1820_1900_C=mean(1820,1900),
                first_tail_change_C=mean(1860,1900)-mean(1820,1860) if t[-1]>=1900 else None,
                mean2180_2220_C=mean(2180,2220),
                second_tail_change_C=mean(2200,2220)-mean(2180,2200) if t[-1]>=2220 else None,
                mean1900_2100_C=mean(1900,2100),mean1950_2100_C=mean(1950,2100),
                plateau_change_C=mean(2050,2100)-mean(1900,1950) if t[-1]>=2100 else None,
                at1790_C=float(np.interp(1790,t,y)) if t[-1]>=1790 else None)

ref=[extract(et,v) for v in ey]
for name in sys.argv[1:]:
    folder=ROOT/name
    raw=folder/'trajectory.jsonl'
    stamp=[raw.stat().st_size,raw.stat().st_mtime_ns]
    cache=folder/'analysis-cache.json'
    cached=json.loads(cache.read_text()) if cache.exists() else {}
    if cached.get('stamp')==stamp:
        rows=cached['rows']
    else:
        rows=[]
        for line in raw.open():
            try:r=json.loads(line)
            except json.JSONDecodeError:break
            if 'batteries' not in r:continue
            r.pop('heat_paths',None);r.pop('gas_path_audit',None);r.pop('valve_pixels',None)
            rows.append(r)
        # Cache compact diagnostics only when the input stayed stable. A live
        # writer may append while we read; never attach an old stamp to new rows.
        if [raw.stat().st_size,raw.stat().st_mtime_ns]==stamp:
            temporary=cache.with_suffix('.tmp')
            temporary.write_text(json.dumps(dict(stamp=stamp,rows=rows)))
            temporary.replace(cache)
    t=np.array([r['time_s'] for r in rows])
    ys=[np.array([r['shells_c'][c+':case:+x'] for r in rows]) for c in ['B10','B17']]
    measured=[extract(t,y) for y in ys]
    checks={}
    def bound(key, value, target, tolerance):
        checks[key]=dict(value=value,target=target,tolerance=tolerance,
                         passes=value is not None and abs(value-target)<=tolerance)
    vent=next((r for r in rows if r.get('venting',{}).get('B10:case:+z',{}).get('open_area_m2',0)>1e-12),None)
    # Report/user interval: 130..150 C, not a fitted target of 130 +/- 5 C.
    bound('first_vent_shell_C',vent['shells_c']['B10:case:+x'] if vent else None,140.,10.)
    late_error=None
    late_slope=None
    late_grid=np.arange(1700.,1756.)
    reference_late_slope=float(np.polyfit(late_grid,np.interp(late_grid,et,ey[0]),1)[0])
    if t[-1]>=1755:
        prediction=np.interp(late_grid,t,ys[0])
        late_error=float(np.mean(prediction-np.interp(late_grid,et,ey[0])))
        late_slope=float(np.polyfit(late_grid,prediction,1)[0])
    bound('B10_preburst_mean_error_C',late_error,0.,5.)
    bound('B10_preburst_slope_K_s',late_slope,reference_late_slope,.05)
    for i,c in enumerate(['B10','B17']):
        front='front400_first_s' if i==0 else 'front400_second_s'
        bound(c+'_front_s',measured[i][front],ref[i][front],10.)
        peak=measured[i]['peaks'][i]
        bound(c+'_peak_time_s',peak['time_s'] if peak else None,ref[i]['peaks'][i]['time_s'],10.)
        # Peak heights have lower weight than shape but a severely weak pulse
        # is still not accepted as a good reproduction of the first two events.
        checks[c+'_peak_height_floor']=dict(value=peak['temperature_C'] if peak else None,
            minimum_C=750.,passes=bool(peak and peak['temperature_C']>=750.))
    # A correct initial drop can be followed by an unphysical-for-this-data
    # reheating hump (048); the later tail alone does not check that interval.
    bound('B10_after_first_pulse_C',measured[0]['at1790_C'],ref[0]['at1790_C'],40.)
    bound('B10_early_tail_change_C',measured[0]['first_tail_change_C'],ref[0]['first_tail_change_C'],15.)
    bound('B10_early_tail_C',measured[0]['mean1820_1900_C'],ref[0]['mean1820_1900_C'],25.)
    bound('B10_tail_C',measured[0]['mean1950_2100_C'],ref[0]['mean1950_2100_C'],20.)
    # Fixed physical-time residual temperatures: a taller short peak cannot
    # compensate for insufficient heat retained after either event.
    for i,c in enumerate(['B10','B17']):
        bound(c+'_second_residual_C',measured[i]['mean2180_2220_C'],ref[i]['mean2180_2220_C'],30.)
        bound(c+'_second_residual_change_C',measured[i]['second_tail_change_C'],ref[i]['second_tail_change_C'],20.)
    secondary=measured[0]['peaks'][1]
    checks['B10_second_response_height_floor']=dict(value=secondary['temperature_C'] if secondary else None,
        minimum_C=750.,passes=bool(secondary and secondary['temperature_C']>=750.))
    bound('B17_plateau_C',measured[1]['mean1900_2100_C'],ref[1]['mean1900_2100_C'],15.)
    bound('B17_plateau_change_C',measured[1]['plateau_change_C'],ref[1]['plateau_change_C'],15.)
    p=measured[0]['peaks'][0]
    checks['first_fast_relaxation']=dict(value=p['drop10_fraction'] if p else None,
        minimum=.5,passes=bool(p and p['drop10_fraction'] is not None and p['drop10_fraction']>=.5))
    checks['first_rise_duration']=dict(value=p['rise10_90_s'] if p else None,
        maximum_s=20.,passes=bool(p and p['rise10_90_s'] is not None and p['rise10_90_s']<=20.))
    a,b=measured[1]['front250_second_s'],measured[1]['front400_second_s']
    width=b-a if a is not None and b is not None else None
    checks['second_rise250_400']=dict(value=width,maximum_s=12.,passes=width is not None and width<=12.)
    ledger_limits={'thermal_residual_j':1e-3,'chemical_residual_j':1e-3,'mass_residual_kg':1e-9,'oxygen_residual_kg':1e-9}
    for k,limit in ledger_limits.items():bound(k,max(abs(r[k]) for r in rows),0.,limit)
    report=dict(scope='Operational first-two-event calibration; not independent validation or confirmed sensor mapping.',
                experiment_csv_sha256=manifest['csv_sha256'],trial=name,end_s=float(t[-1]),
                reference=dict(zip(['T5','T4'],ref)),measured=dict(zip(['B10','B17'],measured)),
                checks=checks,passes=all(c['passes'] for c in checks.values()),
                failed=[k for k,c in checks.items() if not c['passes']])
    (folder/'first-two-report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['trial','end_s','measured','passes','failed']},indent=2))
