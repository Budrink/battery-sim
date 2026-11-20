"""Stream native heat paths; retain finite stocks and locations of gas burning.

Power integrals are quadrature of snapshots, not independent energy closure.
Gas domains use the native probe's id prefixes (inside-/air-/other).
"""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
for name in sys.argv[1:]:
    folder = ROOT / name
    rows=[]
    with (folder/'trajectory.jsonl').open() as stream:
        for line in stream:
            try: r=json.loads(line)
            except json.JSONDecodeError: break
            if 'heat_paths' not in r or r['time_s']<2090: continue
            h=r['heat_paths']
            v=dict(time_s=r['time_s'], domains=h['gas_domain_budgets'], cells={})
            for c in ['B10','B17']:
                b=r['batteries'][c]
                film=h['gas_films'][c+':case:+x']
                link=h['solid_links'][c+' -> '+c+':case:+x']
                v['cells'][c]=dict(shell_C=r['shells_c'][c+':case:+x'],core_C=b['c'],
                    liquid_g=b['liquid_kg']*1000,charge_J=b['charge_j'],
                    chemistry_J=b['chemical_remaining_j'],R2_J=b['R2_j'],ISC_J=b['internal_short_j'],
                    core_stored_J=b['contents_stored_j'],gas_C=film['gas_weighted_c'],
                    gas_into_shell_W=film['power_into_solid_w_snapshot'],
                    core_into_shell_W=link['power_a_to_b_w_snapshot'],
                    core_shell_G_W_K=link['conductance_w_k'],
                    whole_shell_capacity_J_K=sum(s['reference_capacity_j_k'] for k,ls in h['shell_volumes'].items() if k.startswith(c+':case:') for s in ls))
            rows.append(v)
    if not rows: continue
    t=np.array([r['time_s'] for r in rows])
    windows=[]
    for lo,hi in [(2120,2175),(2140,2200)]:
        if t[-1]<hi:continue
        entry=dict(start_s=lo,end_s=hi,gas_R3_delta_J={},cells={})
        for d in rows[0]['domains']:
            z=np.interp([lo,hi],t,[r['domains'][d]['R3_j'] for r in rows])
            entry['gas_R3_delta_J'][d]=float(z[1]-z[0])
        total=sum(entry['gas_R3_delta_J'].values())
        entry['exterior_burn_fraction']=entry['gas_R3_delta_J']['exterior']/total if total else None
        for c in ['B10','B17']:
            changes={}
            for key in ['R2_J','ISC_J','core_stored_J','liquid_g','charge_J','chemistry_J']:
                z=np.interp([lo,hi],t,[r['cells'][c][key] for r in rows]);changes[key]=float(z[1]-z[0])
            entry['cells'][c]=dict(changes=changes)
        windows.append(entry)
    report=dict(scope=__doc__,trial=name,windows=windows,snapshots={str(at):min(rows,key=lambda r:abs(r['time_s']-at)) for at in [2135,2155,2170,2180,2200] if at<=t[-1]})
    (folder/'second-energy-audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(name,json.dumps(windows))
