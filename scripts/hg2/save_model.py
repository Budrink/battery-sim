"""Freeze the accepted HG2 first-pass coefficients independently of run files.

Run from the repository root: python3 -m scripts.hg2.save_model
Existing profiles are never overwritten. This is a parameter library entry,
not a native experiment contract or a promotion of chemistry coefficients.
"""
import hashlib
import json
from pathlib import Path

from .thermal_fixture import fixture, SEED


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(output=Path('examples/battery-models/lg-inr18650hg2-v1.json'),
         fixture_output=Path('examples/calibration/hg2-kit-oil-fixture-v1.json')):
    if output.exists() or fixture_output.exists():
        raise FileExistsError('Choose a new revision; accepted profiles are immutable')
    sources = {'warm_cycling': Path('examples/calibration/hg2-kit-analytic-aging-candidate-20261119-r7.json')}
    for tag in ('calendar', 'cold', 'resistance', 'wltp'):
        sources[tag] = Path(f'examples/calibration/hg2-kit-{tag}-candidate-20261119-all-r1.json')
    laws = {}
    for tag, path in sources.items():
        document = json.loads(path.read_text())
        laws[tag] = dict(coefficients=document if tag == 'warm_cycling' else document['parameters'],
                         source=str(path), source_sha256=sha(path))
    heat_path = Path('examples/calibration/hg2-kit-cycle-heat-candidate-20261119-r3.json')
    heat = json.loads(heat_path.read_text())
    physical = fixture(contact_scale=heat['contents_contact_scale'])
    contents = {k: v for k, v in physical['cells'][0]['thermal'].items()
                if k not in ('initial_temperature_k', 'divisions', 'internal_heat_transfer')}
    shell = physical['shells'][0]
    shell_keys = ('conductivity_w_per_m_k', 'density_kg_m3', 'specific_heat_j_kg_k',
                  'thickness_m', 'contents_contact_h', 'contents_connectivity_per_m2',
                  'seam_contact_h')
    model = dict(
        format_version=1, model_id='lg-inr18650hg2', revision=1,
        manufacturer='LG', designation='INR18650HG2', nominal_capacity_ah=3.,
        geometry=dict(kind='cylinder', outer_diameter_m=.018, outer_height_m=.065,
                      status='nominal envelope; explicit steel shell proxy'),
        selection='User accepted first-pass calibration, 2026-11-19',
        qualification='candidate', native_installed=False,
        generic_laws='scripts/battery_models/aging.py',
        native_charge_aging=dict(implementation='native/core/include/battery_native/electrical/charge_aging.hpp',
            equation='dH/dt=-(k_R1(T)+epsilon*max(I_actual,0)/Qnom)*H',
            default_epsilon=0., coefficient_scope='Per material; empirical capacity fits do not identify microscopic H'),
        thermal=dict(contents=contents, shell={k: shell[k] for k in shell_keys},
            prior=str(SEED), prior_sha256=sha(SEED),
            contents_contact_scale=heat['contents_contact_scale'],
            scope='Intact low-temperature prior; shell damage/rupture laws are not HG2 identified'),
        electrical_heat={k: heat[k] for k in ('soc_percent', 'sustained_resistance_25c_ohm',
                         'entropy_mv_per_k', 'electrical_fit', 'sign', 'temperature_scale', 'acceptance')},
        electrical_heat_source=dict(path=str(heat_path), sha256=sha(heat_path)),
        aging=laws,
        domains=dict(warm_cycling_temperature_c=[25, 40], cold_temperature_c=[0, 10],
            calendar_temperature_c=[0, 10, 25, 40], calendar_soc_percent=[10, 50, 90, 100],
            wltp_profiles=[2, 3, 4],
            unqualified=['Cycling branch interpolation between 10 and 25 C',
                         'Overcharge beyond rated voltage/SOC', 'Thermal runaway', 'Other cell models']),
        composition='Cycle fits already include elapsed-time effects; do not add calendar loss again. '
                    'WLTP modifies the cycling hazard, not an extra damage reservoir. '
                    '10 ms and 1 s resistances are alternative observations, not additive Joule sources.',
        fixture_profile=str(fixture_output),
        evidence='data/calibration/hg2-lifetime-aging-20261119-all-r1/stage-summary.json')
    model['electrical_heat']['resistance_temperature_scaling'] = dict(
        temperature_c=[25., 40.], resistance_ratio=[1., .01537341355/.01836024801],
        interpolation='linear in log(ratio), clamped at endpoints',
        temperature_input='bath temperature, as in conditioned fit; core-temperature feedback unqualified')
    bath = dict(format_version=1, fixture_id='hg2-kit-oil-baths',
        cell_model=model['model_id'], bath_h_w_per_m2_k=heat['bath_h_w_per_m2_k'],
        sensor=dict(side='shell +x', bottom='shell -z',
                    combination='mean; maximum if difference exceeds 3 K'),
        source=str(heat_path), source_sha256=sha(heat_path), qualification='candidate',
        scope='KIT stirred oil baths only; not a transferable cell coefficient')
    for path, value in ((output, model), (fixture_output, bath)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x') as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write('\n')
    return output, fixture_output


if __name__ == '__main__':
    for path in save():
        print(path)
