"""Physical HG2 thermal fixture, prior to electrochemical calibration.

The native cylindrical mesh and explicit steel casing are shared with FSRI.
Only the material thermal seed is transferred; no FSRI heater or gas route.
35.6 J/K is the complete fresh contents capacity (including electrolyte),
not an extra capacity to add to the constituent inventory.
"""
import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

SEED = Path('examples/contracts/fsri30-selfheat-selected-059.json')


def sensor_temperature(side_k, bottom_k):
    """KIT Data Structure v05.3: mean of two NTCs, max if spread >3 K."""
    return max(side_k, bottom_k) if abs(side_k - bottom_k) > 3 else (side_k + bottom_k) / 2


def fixture(*, duration=600., current=3., bath_h=100., bath_k=298.15,
            initial_k=298.15, divisions=(2, 16, 2), resistance=.0186012916667,
            current_profile=None, bath_profile=None, seed=SEED, contact_scale=1.):
    if not math.isfinite(contact_scale) or contact_scale <= 0:
        raise ValueError('Positive contents contact scale required')
    model = json.loads(seed.read_text())['battery_models'][0]
    thermal = deepcopy(model['contents']['thermal'])
    thermal.update(initial_temperature_k=initial_k, divisions=list(divisions),
                   internal_heat_transfer='finite_volume')
    shell = deepcopy(model['shell'])
    if contact_scale != 1.:
        shell['contents_contact_h'] *= contact_scale
        law = shell['contents_connectivity_per_m2']
        for key in ('active_conductance_w_per_k', 'background_conductance_w_per_k',
                    'destroyed_active_conductance_w_per_k', 'destroyed_background_conductance_w_per_k'):
            law[key] *= contact_scale
    shell.update(contents_id='HG2', initial_temperature_k=initial_k)
    # Nominal 18650 outer envelope. HG2 tolerances are not fitted observations.
    outer_r, outer_h = .009, .065
    thickness = shell['thickness_m']
    radius, height = outer_r - thickness, outer_h - 2 * thickness
    side_area = 2 * math.pi * outer_r * outer_h / 4
    # The side annulus includes the cap rims; avoid double-counting those rims.
    cap_area = math.pi * radius ** 2
    boundaries = []
    for face in ('+x', '-x', '+y', '-y', '+z', '-z'):
        boundary = dict(id='bath:' + face, port_id='HG2:case:' + face + ':outer',
                        temperature_k=bath_k,
                        conductance_w_per_k=bath_h * (cap_area if face[1] == 'z' else side_area))
        if bath_profile is not None:
            boundary['temperature_profile'] = bath_profile
        boundaries.append(boundary)
    electrical = dict(resistance_ohm=resistance, terminal_axis='z', current_input='measured',
                      reference_temperature_k=298.15, temperature_log_slope_per_k=0.)
    if current_profile is None:
        electrical['current_a'] = current
    else:
        electrical['current_profile_a'] = current_profile
    return dict(name='HG2 physical cylinder / steel casing / oil bath',
                source='KIT HG2 v2; FSRI059 thermal material prior',
                simulation=dict(duration_s=duration, max_dt_s=.2, minimum_dt_s=.005,
                                output_interval_s=5., stability_factor=.4),
                cells=[dict(id='HG2', material_id='HG2-contents-thermal-prior',
                            geometry=dict(kind='cylinder', dimensions_m=[radius, height]),
                            thermal=thermal, electrical=electrical,
                            runaway=dict(energy_j=0., duration_s=1.))],
                shells=[shell], boundaries=boundaries, ports=[], interfaces=[],
                primary_failures=[], heating_protocols=[],
                metadata=dict(calibration_status='thermal qualification; not HG2 calibrated',
                              geometry_status='nominal 18 x 65 mm cylinder; explicit 0.2 mm steel',
                              thermal_seed=str(seed), thermal_seed_sha256=hashlib.sha256(seed.read_bytes()).hexdigest(),
                              transferred=['contents thermal law including bulk connectivity',
                                           'steel capacity/conductivity and complete contents-contact law'],
                              omitted=['FSRI gas geometry', 'FSRI heater', 'FSRI chemistry rates'],
                              contents_capacity_includes_electrolyte=True,
                              chemistry_mode='thermal qualification only; inventory unchanged, no reaction',
                              bath_h_w_per_m2_k=bath_h,
                              contents_contact_scale=contact_scale,
                              observation=dict(side='HG2:case:+x', bottom='HG2:case:-z',
                                               combine='mean; max if abs(side-bottom)>3 K',
                                               location_status='face averages until exact NTC coordinates known',
                                               source='KIT Data Structure v05.3.xlsx, t_cell_degC')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation: never replace an existing user experiment.
    with args.output.open('x') as stream:
        json.dump(fixture(), stream, indent=2)
        stream.write('\n')
