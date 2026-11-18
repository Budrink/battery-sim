"""Controlled top-lid material test; chemistry and insulation stay unchanged."""
import copy
import math


def lid_variant(source, rate=0.):
    if not math.isfinite(rate) or rate < 0:
        raise ValueError("Lid damage rate must be finite and nonnegative")
    scene = copy.deepcopy(source)
    for model in scene['battery_models']:
        shell = model['shell']
        faces = shell.setdefault('face_materials', {})
        top = faces.setdefault('+z', dict(material_id=shell['material_id'],
                                         conductivity_w_per_m_k=shell['conductivity_w_per_m_k']))
        top['damage_rate_per_s'] = rate
    # No chemistry, pressure, gas route, contact, heat capacity or geometry edit.
    return scene


def event_report(rows, battery):
    events = {}
    previous = None
    for row in rows:
        b = row['batteries'][battery]
        vent = row.get('venting', {}).get(battery+':case:+z', {})
        valve = row.get('valve_pixels', {}).get(battery+':case:+z', [])
        tests = dict(first_lid_open=vent.get('open_area_m2', 0.) > 1e-12,
                     lid_rupture_1mm2=vent.get('other_rupture_m2', 0.) >= 1e-6,
                     R2_above_1W=b['R2_w'] >= 1., R2_above_100W=b['R2_w'] >= 100.)
        for name, passed in tests.items():
            if not passed or name in events:
                continue
            events[name] = dict(sample_s=row['time_s'], previous_sample_s=previous,
                shell_side_c=row['shells_c'].get(battery+':case:+x'),
                lid_c=row['shells_c'].get(battery+':case:+z'),
                contents_mean_c=b['c'], contents_max_c=b['max_c'], R2_w=b['R2_w'],
                lid_thermal_damage=max((p['thermal_damage'] for p in valve), default=None),
                net_lid_energy_out_j=vent.get('transferred_energy_j'),
                net_lid_mass_out_kg=vent.get('net_out_kg'))
        previous = row['time_s']
    return dict(known_until_s=rows[-1]['time_s'] if rows else None, events=events,
                note='First recorded crossings, not exact event times; absent events are censored.')
