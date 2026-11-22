"""Export a checked offline thermal-aging candidate with transfer limitations."""
import argparse
import json
from pathlib import Path

import numpy as np

from .sources import digest, save

PARAMETER_ORDER = (
    'log_a', 'log_b', 'log_d0', 'cycle_voltage_beta', 'logit_fixation_fraction',
    'log_relaxation_days', 'Q0_Ah', 'log_tau0_s', 'log_R00_ohm',
    'transport_persistent', 'transport_labile', 'resistance_persistent',
    'initial_transport_exposure_power', 'transport_thermal_coordinate',
    'resistance_thermal_coordinate', 'log_calendar_coefficient_per_day',
    'calendar_voltage_beta', 'calendar_thermal_coordinate',
    'cycle_thermal_coordinate', 'fixation_thermal_coordinate',
    'charge_excursion_power', 'resistance_labile', 'recovery_power',
    'labile_feedback_weight', 'log_calendar_feedback_multiplier',
    'fixation_voltage_beta',
    'log_committed_conversion_days',
    'log_cold_cycle_weight', 'cold_cycle_thermal_coordinate',
    'charge_current_power', 'labile_capacity_fraction', 'structural_feedback_power',
    'log_pulse_exposure_weight',
    'cold_charge_current_power',
    'recovery_thermal_coordinate',
)

# Legacy export budget. New campaigns may explicitly declare a different
# numerical screen; it is recorded separately from experimental fit errors.
FORCING_ERROR_BUDGET_AH = .005


def metrics(reports):
    values = np.array([p['error_ah'] for r in reports for p in r['predictions']
                       if p['repeat'] == 1])
    per_cell = []
    for report in reports:
        errors = np.array([p['error_ah'] for p in report['predictions']
                           if p['repeat'] == 1])
        if not len(errors) or not np.isfinite(errors).all():
            raise ValueError('Missing or nonfinite second-repeat evidence')
        per_cell.append(dict(cell=report['cell'], points=len(errors),
                             rmse_ah=float(np.sqrt(np.mean(errors**2))),
                             bias_ah=float(errors.mean()), max_abs_ah=float(max(abs(errors)))))
    if not len(values):
        raise ValueError('Empty experimental evidence')
    return dict(cells=len(reports), points=len(values), per_cell=per_cell,
                rmse_ah=float(np.sqrt(np.mean(values**2))),
                bias_ah=float(values.mean()), p95_absolute_ah=float(np.quantile(abs(values), .95)),
                max_abs_ah=float(max(abs(values))),
                within_0_1ah=int((abs(values)<=.1).sum()))


def export(run, numerical, transfer, destination, *, forcing_error_budget_ah=FORCING_ERROR_BUDGET_AH):
    if not np.isfinite(forcing_error_budget_ah) or forcing_error_budget_ah <= 0:
        raise ValueError('A positive finite numerical error budget is required')
    if destination.exists():
        raise FileExistsError('Preserve previous profiles; use a new path')
    frozen_path = run/'frozen-candidate.json'
    frozen = json.loads(frozen_path.read_text())
    plan = json.loads((run/'plan.json').read_text())
    checks = json.loads((numerical/'report.json').read_text())
    transfer_plan = json.loads((transfer/'plan.json').read_text())
    if checks['profile_sha256'] != digest(frozen_path) or transfer_plan['profile_sha256'] != digest(frozen_path):
        raise ValueError('Checks must use exactly the exported coefficients')
    if checks['coarse'] != plan['inputs'] or transfer_plan['inputs'] != plan['inputs']:
        raise ValueError('Checks must use the fitted input history')
    if bool(frozen.get('calendar_quadrature'))!=bool(plan.get('calendar_quadrature')):
        raise ValueError('Calendar law and fit forcing disagree')
    if checks.get('coarse_calendar')!=plan.get('calendar_quadrature') or transfer_plan.get('calendar_quadrature')!=plan.get('calendar_quadrature'):
        raise ValueError('Calendar checks must use fitted quadrature')
    if bool(frozen.get('pulse_exposure'))!=bool(plan.get('pulse_exposure')):raise ValueError('Pulse law and fit forcing disagree')
    if checks.get('coarse_pulse')!=plan.get('pulse_exposure') or transfer_plan.get('pulse_exposure')!=plan.get('pulse_exposure'):raise ValueError('Pulse checks must use fitted forcing')
    for row in checks['cells']:
        numbers = [row[k] for k in ('capacity_grid_max_ah', 'capacity_tolerance_max_ah',
                                    'minimum_stock', 'stock_residual')]
        if not np.isfinite(numbers).all() or min(numbers[0], numbers[1], numbers[3]) < 0:
            raise ValueError('Invalid numerical qualification evidence')
        if (row['capacity_grid_max_ah'] > forcing_error_budget_ah or row['capacity_tolerance_max_ah'] > 1e-5
                or not row['cutoff_events_equal'] or not row['persistent_monotone']
                or row['minimum_stock'] < -1e-12 or row['stock_residual'] > 1e-12):
            raise ValueError('Numerical qualification failed')
        if ('minimum_young' in row and (row['minimum_young'] < -1e-12 or row['minimum_mature'] < -1e-12 or not row['irreversible_monotone'])):
            raise ValueError('Age-structured stock qualification failed')
    if len(checks['cells']) < 6:
        raise ValueError('At least six forcing-refinement checks required')
    fitted = json.loads((run/'report.json').read_text())
    transferred = json.loads((transfer/'report.json').read_text())
    if set(plan['fit']) != {r['cell'] for r in fitted}:
        raise ValueError('Incomplete fit replay')
    if set(transfer_plan['cells']) != {r['cell'] for r in transferred}:
        raise ValueError('Incomplete physical-cell replay')
    order = list(PARAMETER_ORDER[:len(frozen['parameters'])])
    if (frozen.get('separate_cold_current') or frozen.get('independent_recovery_activation')) and not frozen.get('pulse_exposure'):
        order[32]='reserved_inactive_pulse_slot'
    if frozen.get('independent_recovery_activation') and not frozen.get('separate_cold_current'):
        order[33]='reserved_inactive_cold_current_slot'
    if len(order) != len(frozen['parameters']):
        raise ValueError('Unsupported parameter layout')
    profile = dict(frozen, format_version=1, model_id='panasonic-ncr18650b',
        qualification='candidate', parameter_order=order, native_installed=False,
        law=dict(stocks='A=1-P-L; all generation A->L; fixation L->P; recovery L->A',
            generation='[(a/(P+L+d0)+b*(P+wL)^2)*charge_rate + calendar_rate*(1/(P+L+d0)+k*b/a*(P+wL)^2)]*A',
            fixation='f/relaxation_days * exp(theta_fix*(1-298.15/T)) * L',
            recovery='(1-f)/relaxation_days * (1-P)^n * L',
            exposure='Measured voltage/temperature and causal positive charge since last discharge; excursion normalized by3.25Ah; rate exposure by3250Ah',
            observation='Conditional two-volume charge circuit; capacity at its own voltage cutoff; Q=Q0*(1-P)'),
        metrics=dict(withheld_second_repeats=metrics(fitted),
                     other_physical_cells=metrics([r for r in transferred if r['cell'] not in plan['fit']])),
        limits=[
            'Conditional measured load/temperature and initial rest voltage; not an autonomous lifetime heat model.',
            'Initial transport characterized per physical cell; no claim of uniquely identified microscopic stocks.',
            'Second repeats and other physical cells excluded from coefficient fitting, but inspected during development.',
            'Final physical cells remain sealed. Numerical qualification is not experimental validation.',
            'Full forced-current continuation after the predicted cutoff is a distinct boundary; voltage audit may fail.',
            'No native/CUDA, continuous lifetime energy-ledger or thermal-runaway qualification.',
        ],
        evidence=dict(run=str(run), numerical=str(numerical), transfer=str(transfer),
            exporter_sha256=digest(Path(__file__)),
            frozen_sha256=digest(frozen_path),
            fit_report_sha256=digest(run/'report.json'),
            numerical_report_sha256=digest(numerical/'report.json'),
            transfer_report_sha256=digest(transfer/'report.json'),
            source_sha256={p.name:digest(p) for p in sorted((run/'source').iterdir()) if p.is_file()},
            fit_cells=plan['fit'], check_cells=transfer_plan['cells'],
            input_identity=plan.get('input_identity',{}),
            legacy_fit_plan=plan.get('legacy_fit_plan'),
            legacy_fit_sha256=plan.get('legacy_fit_sha256'),
            fit_extension_plan=plan.get('fit_extension_plan'),fit_extension_sha256=plan.get('fit_extension_sha256'),
            final_opened=False, offline_numerical_checks_passed=True,
            forcing_error_budget_ah=float(forcing_error_budget_ah),
            maximum_forcing_grid_error_ah=max(row['capacity_grid_max_ah'] for row in checks['cells']),
            experimental_transfer_accepted=False))
    if frozen.get('calendar_quadrature'):
        profile['law']['calendar_forcing']='Measured right-endpoint duration in narrow joint V/T bins; explicit inherited gap boundaries; own duration ledger'
    if frozen.get('thermal_recovery'):
        profile['law']['recovery_temperature']='Same measured exp(theta_fix*(1-298.15/T)) clock for fixation and recovery; no extra coefficient'
    if frozen.get('independent_recovery_activation'):
        profile['law']['recovery_temperature']='Independent exp(theta_recovery*(1-298.15/T)) clock for L->A; same finite stocks, one common activation coordinate, no cell/protocol coefficients'
    if frozen.get('recombination_complement'):
        profile['law']['fixation']='[f+(1-f)*(1-(1-P)^n)]/relaxation_days * exp(theta_fix*(1-298.15/T)) * L'
        profile['law']['recombination']='Recovery outcome (1-f)*(1-P)^n; its complement fixes the defect. Same finite A/L/P, no new coefficient; n=0 recovers the original branching law.'
    profile['law']['forcing_potential']=frozen.get('forcing_potential','terminal')
    if frozen.get('forcing_potential')=='fresh-ohmic':
        profile['law']['forcing_potential']='Vterminal-I*Rfresh(T); removes only independently characterized fresh series IR, not dynamic or aged polarization; original measured current and temperature, zero-current gap assumption'
        profile['law']['forcing_electrical_sha256']=frozen['forcing_electrical_sha256']
    if frozen.get('initial_reference_boundary'):
        profile['law']['initial_state']='P=L=0 denotes incremental damage at the first measured reference; initial Q/tau/R already include conditioning. Q scale fixed to measured electrical reference, not refitted.'
        profile['limits'].append('Pre-reference conditioning is represented by the measured initial boundary, not independently predicted; raw chronology is unchanged.')
    if len(frozen['parameters'])>31:
        profile['law']['generation']=profile['law']['generation'].replace('(P+wL)^2','(P+wL)^m')
        profile['law']['feedback_exponent']='Shared fitted m>=1; m=2 reproduces the inherited quadratic law'
    if 'dynamic_electrical' in frozen:
        profile['law']['observation']='Measured-I/T passive three-volume charge circuit; own voltage cutoff; Q=Q0*(Qfresh/Qreference)*(1-P)'
        profile['law']['age_transport']=frozen.get('age_transport_law','exponential')+' nonnegative age excess; only fresh transport receives its Arrhenius temperature factor'
        if frozen.get('age_transport_law')=='depletion':
            profile['law']['age_transport']='tau=tau_fresh+tau_scale*(aP+bL)/(1-P-L); R=R_fresh+R_scale*(cP+dL)/(1-P-L); measured T acts on fresh transport; requires positive remaining fraction'
            profile['limits'].append('Depletion transport is a tested effective-path hypothesis, not measured porosity; exactly zero remaining fraction is explicitly unsupported, never clamped.')
        if frozen['dynamic_electrical'].get('age_temperature_law')=='shared':
            profile['law']['age_transport']=profile['law']['age_transport'].replace('only fresh transport receives its Arrhenius temperature factor','fresh and age excess both receive the independently characterized Arrhenius activation').replace('measured T acts on fresh transport','measured T acts on both fresh and age transport')
    if len(frozen['parameters'])>25:
        profile['law']['fixation']='f/relaxation_days * exp(theta_fix*(1-298.15/T)+beta_fix*(V-4.0)) * L'
    if frozen.get('age_structured',len(frozen['parameters'])==27):
        profile['component']='age_structured_calendar_maturation'
        profile['law'].update(stocks='A+Y+C+P=1; Y reversible; C committed transport damage; P permanently lost capacity',
            generation='Same finite-stock generation with D=P+C+Y, S=P+w*(C+Y); A->Y',
            fixation='Y->C: f/relaxation_days * thermal_potential_multiplier * Y',
            committed_conversion='C->P: exp(-log_committed_conversion_days) * thermal_potential_multiplier * C',
            recovery='Y->A: (1-f)/relaxation_days * (1-P-C)^n * Y',
            transport_stocks='Permanent transport uses P+C; reversible transport uses Y. Q uses P only.')
        profile['limits'].append('Committed precursor is a reduced phenomenological state, not an independently identified chemical species.')
    if len(frozen['parameters'])>28:
        profile['law']['cycle_temperature']='[exp(theta_warm*x)+w_cold*exp(-theta_cold*x)]/(1+w_cold), x=1-298.15/T; both weighted charge routes share finite stocks'
    if len(frozen['parameters'])>29:
        profile['law']['cycle_current']='((1+abs(I_measured)/3.25 A)/1.5)^gamma; measured positive-counter weighting; finite at zero current'
    if frozen.get('separate_cold_current'):
        profile['law']['cycle_current']='Separate common warm/cold powers of ((1+abs(I_measured)/3.25 A)/1.5); cold power nonnegative in fit; both use original positive charge and the same finite damage stocks'
        profile['limits'].append('Separate rate response is a phenomenological hypothesis, not a measured lithium-plating inventory or an added heat source.')
    if len(frozen['parameters'])>30:
        profile['law']['observation']='Measured-I/T passive three-volume charge circuit; own voltage cutoff; available capacity after preceding full charge'
        profile['law']['capacity']='Q=Q0*(Qfresh/Qreference)*(1-P-kappa*L), 0<=kappa<=1; reversible blocking changes available capacity after recharging, not stored charge'
    if frozen.get('pulse_exposure'):
        profile['law']['pulse_clock']=frozen.get('pulse_clock','reference-transport')
        profile['law']['pulse_threshold_a']=frozen.get('pulse_threshold_a',0.)
        profile['law']['pulse_thermal_response']='warm branch only' if frozen.get('warm_pulse') else 'shared warm/cold cycle response'
        if frozen.get('pulse_discharge_loaded'):
            profile['law']['pulse_loading']='Additional pulse generation only at measured I<-0.01A; existing current exponent reused; filter relaxes across zero-current gaps without extra pulse generation; ordinary charge/calendar branches remain active.'
        if frozen.get('pulse_charge_depth'):
            profile['law']['pulse_charge_depth']='Reuse charge_excursion_power on causal past charge /3.25Ah; hold the completed charge through a discharge-pulse train; no future cycle size or new coefficient; zero unsupported/unmobilized depth explicitly excluded in forcing ledger'
        profile['law']['pulse_potential']=frozen.get('pulse_potential','terminal')+'; fresh-ohmic removes only independently characterized series IR, not full electrode polarization'
        profile['law']['load_transient_exposure']='tau*z_dot=I-z, integral (I-z)^2 dt/(3600*3.25*3250); fixed fresh reference tau; one common positive weight added to charge exposure, same finite A->L stock'
        if frozen.get('pulse_threshold_a',0.) or frozen.get('pulse_clock','reference-transport')!='reference-transport':
            profile['law']['load_transient_exposure']='tau*z_dot=I-z; integral max(abs(I-z)-threshold_a,0)^2 dt/(3600*3.25*3250); explicit frozen clock and common constitutive threshold; same finite A->L stock'
        profile['limits'].append('Load-transient damage is a research hypothesis; gaps assume zero current, not a measured microscopic strain or heat source.')
    save(destination, profile)
    return profile


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('run','numerical','transfer','destination'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--forcing-error-budget-ah',type=float,default=FORCING_ERROR_BUDGET_AH,
                        help='Explicit numerical screen, reported separately from experimental error')
    args=parser.parse_args()
    export(args.run,args.numerical,args.transfer,args.destination,
           forcing_error_budget_ah=args.forcing_error_budget_ah)
