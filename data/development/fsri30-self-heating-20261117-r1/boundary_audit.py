"""Audit the altered heater boundary separately from experimental curve scores."""
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
trial = root / (sys.argv[1] if len(sys.argv)>1 else 'trial-007-cut165-boundary')
rows = []
with (trial / 'trajectory.jsonl').open() as stream:
    for line in stream:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            break
        if 'batteries' not in row:
            continue
        b = row['batteries']['B10']
        links = row.get('heat_paths', {}).get('solid_links', {})
        outward = {k: v['power_a_to_b_w_snapshot'] for k, v in links.items()
                   if k.startswith('B10 -> B10:case:')}
        films = row.get('heat_paths', {}).get('gas_films', {})
        film_power = {k: v['power_into_solid_w_snapshot'] for k,v in films.items()
                      if k.startswith('B10:case:')}
        rows.append(dict(time_s=row['time_s'], shell_C=row['shells_c']['B10:case:+x'],
                         contents_C=b['c'], R2_W=b['R2_w'], R2_J=b['R2_j'],
                         ISC_J=b['internal_short_j'], charge_J=b['charge_j'],
                         contents_stored_J=b['contents_stored_j'],
                         evaporated_kg=b['evaporated_kg'],
                         heater=row['heaters']['fsri-film-ramp'],
                         outward_solid_link_power_W=outward,
                         exterior_gas_to_shell_power_W=film_power))
cut = next((r for r in rows if r['heater']['cutoff_s'] >= 0), None)
before = [r for r in rows if cut and r['time_s'] >= cut['time_s'] and r['ISC_J'] < 1e-6]
after = [r for r in rows if cut and r['time_s'] >= cut['time_s']]
burst = next((r for r in after if r['shell_C'] >= 400), None)
report = dict(scope='Fresh full CUDA with changed heater boundary. Not an FSRI fit or independent validation.',
              status=json.loads((trial/'result.json').read_text())['status'],
              cutoff=cut, last_post_cut_pre_ISC=before[-1] if before else None,
              first_post_cut_shell400=burst,
              maximum_heater_after_latch_W=max((r['heater']['power_w'] for r in after), default=None))
if before:
    first, last = before[0], before[-1]
    delta = {k:last[k]-first[k] for k in ['time_s','contents_C','R2_J','ISC_J',
                                        'charge_J','contents_stored_J','evaporated_kg']}
    report['pre_ISC_delta'] = delta
    report['pre_ISC_R2_power_increase_W'] = last['R2_W']-first['R2_W']
    report['last_pre_ISC_all_solid_links_outward'] = (
        len(last['outward_solid_link_power_W']) == 6 and
        min(last['outward_solid_link_power_W'].values()) > 0)
    report['last_pre_ISC_all_gas_films_cooling_shell'] = (
        len(last['exterior_gas_to_shell_power_W']) == 6 and
        max(last['exterior_gas_to_shell_power_W'].values()) < 0)
    # Outward solid links alone do not close the gas/shell storage budget.
    report['interpretation_limit'] = ('R2 energy and heater latch are measured. Solid-link snapshots are not '
        'integrated heat ledgers; shell/gas storage can contribute. Isolated no-ISC/no-heater regression '
        'and full before-ISC trajectory must be considered together.')
(trial/'boundary-audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))

if cut and before:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    prefix=[r for r in rows if r['time_s']>=cut['time_s']-20 and r['ISC_J']<1e-6]
    t=[r['time_s'] for r in prefix]
    fig,axes=plt.subplots(2,1,sharex=True,figsize=(10,6))
    axes[0].plot(t,[r['shell_C'] for r in prefix],label='B10 shell +x')
    axes[0].plot(t,[r['contents_C'] for r in prefix],label='B10 contents mean')
    axes[1].plot(t,[r['heater']['power_w'] for r in prefix],label='External heater')
    axes[1].plot(t,[r['R2_W'] for r in prefix],label='R2 chemical power')
    for ax in axes:
        ax.axvline(cut['heater']['cutoff_s'],ls='--',color='black',label='Heater latched off')
        ax.legend();ax.grid(alpha=.3)
    axes[0].set_ylabel('Temperature, C');axes[1].set_ylabel('Power, W')
    axes[1].set_xlabel('Original physical time, s')
    fig.suptitle('Full CUDA boundary diagnostic: before any electrical discharge')
    fig.tight_layout();fig.savefig(trial/'heater-off-before-ISC.png',dpi=150);plt.close(fig)
