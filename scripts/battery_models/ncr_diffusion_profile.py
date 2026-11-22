"""Export a numerically checked offline candidate; never promote native physics."""
import argparse
import json
from pathlib import Path

from .maturation import coefficients
from .sources import digest, save


def export(fitted, qualification, destination):
    if destination.exists():
        raise FileExistsError('Preserve existing profiles; use a new version')
    frozen_path = fitted / 'frozen-candidate.json'
    frozen = json.loads(frozen_path.read_text())
    plan = json.loads((fitted / 'plan.json').read_text())
    checks = json.loads((qualification / 'report.json').read_text())
    reports = json.loads((fitted / 'report.json').read_text())
    forecast = json.loads((fitted / 'forecast.json').read_text())
    if not checks['qualified_offline'] or not checks['same_inputs_as_fit']:
        raise ValueError('Export requires passing numerical checks on the fitted inputs')
    if checks['frozen_sha256'] != digest(frozen_path):
        raise ValueError('Numerical checks belong to different parameters')
    if checks['input_manifests'][0]['sha256'] != plan['input_manifest_sha256']:
        raise ValueError('Numerical checks belong to different input history')
    if not frozen.get('thermal_transport') or not frozen.get('thermal_additive'):
        raise ValueError('This profile family requires the additive thermal observation')
    order = ['log_a', 'log_b', 'log_d0', 'voltage_beta', 'logit_fixation_fraction',
             'log_tau_days', 'Q0_Ah', 'log_tau0_s', 'log_R00_ohm', 'kP', 'kL',
             'kR', 'initial_transport_alpha', 'theta_tau', 'theta_R']
    if len(frozen['parameters']) == 16:
        order.append('generation_power')
    if len(order) != len(frozen['parameters']):
        raise ValueError('Unknown parameter layout')
    metrics = [{k: v for k, v in row.items() if k not in ('events', 'parameters')}
               for row in reports]
    limits = [
        'Conditional measured temperature and initial rest voltage; no free thermal/lifetime prediction.',
        'Initial tau/R characterized per cell. No blind transfer or unique microscopic identification.',
        'No continuous lifetime charge/energy ledger qualification or native/CUDA installation.',
        'Final physical cells remain sealed. Second repeats have been inspected during development.',
    ]
    for row in reports:
        if row['capacity_over_tolerance_count']:
            limits.append(f"{row['cell']}: {row['capacity_over_tolerance_count']} second-repeat points "
                          f"exceed 0.1 Ah; maximum {row['capacity_max_abs_ah']:.6f} Ah.")
    if any(row.get('first_capacity_max_abs_ah', 0.) > .1 for row in forecast['cases']):
        limits.append('Temporal development forecast fails 0.1 Ah; full-curve fit is not validated extrapolation.')
    source_names = ('diffusion_aging_model.py', 'diffusion_aging_observation.py',
                    'maturation.py', 'maturation_kernel.cpp', 'charge_diffusion.py')
    profile = dict(
        format_version=1, model_id='panasonic-ncr18650b',
        component='maturation_with_conditional_diffusion_cutoff',
        qualification='candidate', native_installed=False,
        parameters=frozen['parameters'], parameter_order=order,
        coefficients=coefficients(frozen['parameters'][:6]),
        electrical_common=frozen['common'],
        reference=dict(tau_s=frozen['tau_reference_s'], r_ohm=frozen['r_reference_ohm'],
                       inverse_temperature_coordinate=frozen['thermal_reference_coordinate']),
        law='D=P+L; G=(a/(D+d0)+b*D^n)*weighted_positive_rate*(1-D)/(1-P); '
            'Pdot=f*L/tau; Ldot=G-[f+(1-f)*(1-P)^2]*L/tau',
        observation='Q=Q0*(1-P); additive thermal/damage transport in diffusion_aging_observation.py; '
                    'physical CC voltage cutoff. No recovery of charge or irreversible stock.',
        initial_transport=frozen['initial_transport'], thermal_transport=True,
        thermal_additive=True, shared_damage_transport=frozen.get('shared_damage_transport', False),
        generation_power=frozen['generation_power'],
        boundaries='Measured initial rest voltage and median temperature per discharge; '
                   'initial tau/R characterize each cell. Temperature sensor location unconfirmed.',
        scope='Fit117/079/081 first repeats; second repeats excluded from objective; '
              '118 development check; final physical cells sealed.',
        selection='Development candidate; numerical qualification is not experimental validation.',
        metrics=metrics, forecast=forecast, limits=limits,
        evidence=dict(run=str(fitted), frozen_sha256=digest(frozen_path),
                      report_sha256=digest(fitted / 'report.json'),
                      input_source=plan['input_source'], input_manifest_sha256=plan['input_manifest_sha256'],
                      numerical_report=str(qualification / 'report.json'),
                      numerical_report_sha256=digest(qualification / 'report.json'),
                      offline_numerical_checks_passed=True,
                      numerical_reference_mode=checks['reference_mode'],
                      numerical_max_capacity_refinement_ah=max(r['cutoff_refinement_max_ah'] for r in checks['rows']),
                      source_sha256={n: digest(Path(__file__).with_name(n)) for n in source_names},
                      native_cuda_checked=False, experimental_transfer_accepted=False,
                      final_validation_opened=False))
    save(destination, profile)
    return profile


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fitted', type=Path)
    parser.add_argument('qualification', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    export(args.fitted, args.qualification, args.destination)
