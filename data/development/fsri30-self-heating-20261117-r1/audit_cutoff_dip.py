"""Stored-energy and sampled-flow audit of the 020 heater-off diagnostic.

No trajectory or constitutive parameters are modified. Snapshot quadrature is
reported separately from strict solver energy residuals.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
TRIAL = ROOT / 'trial-020-access-cut165'
rows = []
maximum_thermal_residual = 0.0
for line in (TRIAL / 'trajectory.jsonl').open():
    raw = json.loads(line)
    if 'heat_paths' not in raw:
        continue
    maximum_thermal_residual = max(maximum_thermal_residual, abs(raw['thermal_residual_j']))
    if not 1715 <= raw['time_s'] <= 1765:
        continue
    h = raw['heat_paths']
    b = raw['batteries']['B10']
    faces = {k: v for k, v in h['shell_volumes'].items() if k.startswith('B10:case:')}
    capacities = {k: sum(v['reference_capacity_j_k'] for v in vs) for k, vs in faces.items()}
    energies = {k: sum(v['reference_capacity_j_k'] * v['c'] for v in vs) for k, vs in faces.items()}
    powers = dict(core=0., heater=0., other_solid=0., gas=0.)
    for key, link in h['solid_links'].items():
        a, z = key.split(' -> ')
        sign = int(z in faces) - int(a in faces)
        if not sign:
            continue
        other = a if z in faces else z
        group = 'core' if other == 'B10' else 'heater' if other == 'heater' else 'other_solid'
        powers[group] += sign * link['power_a_to_b_w_snapshot']
    powers['gas'] = sum(v['power_into_solid_w_snapshot'] for k, v in h['gas_films'].items() if k in faces)
    powers['net'] = sum(powers.values())
    rows.append(dict(time_s=raw['time_s'], shell_display_C=raw['shells_c']['B10:case:+x'],
                     shell_instant_C=energies['B10:case:+x']/capacities['B10:case:+x'],
                     whole_shell_mean_C=sum(energies.values())/sum(capacities.values()),
                     whole_shell_energy_relative_J=sum(energies.values()),
                     whole_shell_capacity_J_K=sum(capacities.values()),
                     shell_x_capacity_J_K=capacities['B10:case:+x'],
                     core_C=b['c'], core_stored_J=b['contents_stored_j'],
                     R2_J=b['R2_j'], R2_W=b['R2_w'], ISC_J=b['internal_short_j'],
                     charge_J=b['charge_j'], heater=raw['heaters']['fsri-film-ramp'],
                     shell_inward_power_W=powers))

before = [r for r in rows if r['heater']['cutoff_s'] >= 0 and r['ISC_J'] < 1e-6]
first, last = before[0], before[-1]
t = np.array([r['time_s'] for r in before])
duration = t[-1] - t[0]
integrals = {key: float(np.trapz([r['shell_inward_power_W'][key] for r in before], t))
             for key in first['shell_inward_power_W']}
energy_change = last['whole_shell_energy_relative_J'] - first['whole_shell_energy_relative_J']
# The extrema of a piecewise-linear 10 s difference occur at sample knots or
# knots displaced by 10 s. This does not claim sub-sample temporal resolution.
all_pre = [r for r in rows if r['ISC_J'] < 1e-6]
times = np.array([r['time_s'] for r in all_pre])
temperatures = np.array([r['shell_display_C'] for r in all_pre])
starts = np.unique(np.r_[times, times - 10])
starts = starts[(starts >= times[0]) & (starts + 10 <= times[-1])]
drops = np.interp(starts, times, temperatures) - np.interp(starts + 10, times, temperatures)
i = int(np.argmax(drops))
report = dict(
    scope='020 altered heater boundary; not an experimental fit. All times physical.',
    cutoff_s=first['heater']['cutoff_s'], first_post_cut_sample=first, last_pre_ISC_sample=last,
    sampled_interval_s=duration,
    displayed_shell_drop_K=first['shell_display_C'] - last['shell_display_C'],
    maximum_interpolated_10s_drop=dict(start_s=float(starts[i]), drop_K=float(drops[i])),
    whole_shell_energy_change_J=energy_change,
    required_mean_net_shell_power_W=energy_change/duration,
    sampled_shell_inward_energy_J=integrals,
    snapshot_quadrature_difference_J=energy_change-integrals['net'],
    snapshot_quadrature_limit='Endpoint powers integrated over sparse outputs, not an independent exact per-interface ledger.',
    maximum_strict_global_thermal_residual_J=maximum_thermal_residual,
    core_energy_change_J=last['core_stored_J']-first['core_stored_J'],
    core_temperature_change_K=last['core_C']-first['core_C'],
    R2_energy_change_J=last['R2_J']-first['R2_J'],
    ISC_energy_change_J=last['ISC_J']-first['ISC_J'],
    charge_change_J=last['charge_J']-first['charge_J'],
    snapshots=rows)
(TRIAL/'cutoff-dip-audit.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='snapshots'}, indent=2))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
for key, label in [('shell_display_C','B10 shell +x (monitor)'),
                   ('whole_shell_mean_C','Whole can, capacity-weighted'), ('core_C','Contents mean')]:
    axes[0].plot([r['time_s'] for r in all_pre], [r[key] for r in all_pre], label=label)
for key in ['gas','core','heater','net']:
    axes[1].plot(t,[r['shell_inward_power_W'][key] for r in before],label=key+' -> can')
axes[1].plot(t,[r['R2_W'] for r in before], '--',label='R2 generated inside contents')
for ax in axes:
    ax.axvline(report['cutoff_s'],color='black',ls=':',label='Heater switched off')
    ax.grid(alpha=.3)
    ax.legend()
axes[0].set_ylabel('Temperature, C')
axes[1].set_ylabel('Power, W (positive into can)')
axes[1].set_xlabel('Original physical time, s')
fig.suptitle('020 diagnostic: heater off at 165 C; interval before electrical short')
fig.tight_layout()
fig.savefig(TRIAL/'cutoff-dip-audit.png',dpi=150)
