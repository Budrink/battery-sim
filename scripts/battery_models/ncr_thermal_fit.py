"""Shared multi-regime aging calibration; physical-cell split enforced.

First repeats of publisher-fit cells enter the objective. Previously fitted
development cells require an explicit inherited fit plan. Second repeats and
remaining physical cells are evaluated after freezing. Final cells stay sealed.
"""
import argparse
from collections import OrderedDict
import json
from pathlib import Path
import shutil
import time

import numpy as np
from scipy.optimize import least_squares

from .diffusion_aging_model import read_profile
from .ncr_thermal_inputs import load
from .thermal_maturation import Simulator, observe, IntegrationLimitError
from .sources import save, digest
from .ncr_charge_excursions import attach
from .ncr_aging_voltage import prepare as prepare_voltage, residual as voltage_residual
from .bounded_difference import jacobian
from .ncr_aging_split import training_allowed

SEED=Path('examples/battery-models/panasonic-ncr18650b-diffusion-aging-research-v2.json')


def run(
    output, inputs, cells, checks=(), seed=None, max_nfev=200, optimizer="least-squares", calendar_voltage_limit=15., age_transport_limit=400.,
    voltage=False, shared_feedback=False, targets=None, thermal_fixation=False,recombination_complement=False,independent_recovery_activation=False,
    excursions=None, separate_resistance=False, target_weight=1.,
    voltage_scale=.06, tolerance_priority=False, recovery_power=False,dynamic_voltage=False,live_monitor=True,dynamic_voltage_boundary="forced-source",
    voltage_precutoff=False, structural_feedback=False, calendar_feedback=False, separate_cold_current=False, warm_pulse=False,
    fit_thermal_observation=False, legacy_fit_plan=None, dynamic_electrical=None, coordinate_objective=False, fit_passivation=False, linearized_cutoff=False, age_transport_law='exponential', voltage_fixation=False, age_structured=False, active_only=None, dual_cycle_temperature=False, current_dependent=False, cutoff_center_seed=False, labile_capacity=False, calendar_quadrature=None, thermal_recovery=False, chain_cutoff=False, feedback_power=False, jacobian_workers=1, fit_extension_plan=None, initial_reference_boundary=False, pulse_exposure=None, mapped_inputs=False, cell_major_jacobian=False, kinetic_difference_step=1e-5, jacobian_refresh_interval=1, capacity_loss="legacy", freeze_fresh_capacity_scale=False, search_metric="columns", capacity_coordinate_cell=None, stop_at_capacity_rmse=None, forcing_float64=False, variational_jacobian=False, numerical_guard=None,
):
    if variational_jacobian and (not forcing_float64 or not chain_cutoff or capacity_loss!='mean-square-v1' or targets or age_transport_law!='linear' or initial_reference_boundary or not shared_feedback or not thermal_recovery or not independent_recovery_activation or not warm_pulse or recombination_complement or age_structured or voltage_fixation):
        raise ValueError('Variational Jacobian requires the qualified two-state float64 law and ordinary own-cutoff MSE')
    if stop_at_capacity_rmse is not None and (not np.isfinite(stop_at_capacity_rmse) or stop_at_capacity_rmse<=0 or optimizer!='bounded-gn' or not chain_cutoff or capacity_loss!='mean-square-v1'):
        raise ValueError('Capacity target requires positive RMS and bounded GN with actual mean-square cutoff loss')
    if search_metric!="columns" and optimizer!="bounded-gn":raise ValueError("Explicit search metric requires bounded GN")
    if capacity_coordinate_cell and (optimizer!='bounded-gn' or not chain_cutoff or capacity_loss!='mean-square-v1' or targets):
        raise ValueError('Implicit capacity coordinate requires bounded GN, actual cutoff and ordinary capacity MSE')
    if capacity_coordinate_cell and (jacobian_workers!=1 or not cell_major_jacobian):
        raise ValueError('Implicit capacity coordinate requires serial cell-major derivatives')
    if capacity_loss not in ("legacy", "soft-l1-v1", "mean-square-v1"):raise ValueError("Unknown capacity loss")
    if capacity_loss!="legacy" and (not chain_cutoff or tolerance_priority):raise ValueError("Robust capacity loss requires chain cutoff without outlier amplification")
    from .capacity_fit_loss import residual as capacity_residual
    from .standard_capacity_trend import sample_state, curve as standard_curve
    if not 1e-9<=kinetic_difference_step<=1e-3:raise ValueError("Unsupported kinetic difference step")
    if jacobian_refresh_interval!=1 and optimizer!="bounded-gn":raise ValueError("Secant updates require bounded GN")
    if not np.isfinite(age_transport_limit) or not 400.<=age_transport_limit<=2000.:
        raise ValueError("Age transport search limit must be in [400,2000]")
    if age_transport_limit!=400. and age_transport_law!='linear':
        raise ValueError("Expanded transport bounds require the linear observer")
    if not np.isfinite(calendar_voltage_limit) or not 15.<=calendar_voltage_limit<=30.:
        raise ValueError("Calendar voltage search limit must be in the qualified range [15,30]")
    if thermal_recovery and (age_structured or voltage_fixation):raise ValueError('Common thermal clock requires two-state law without voltage fixation')
    if recombination_complement and (age_structured or not recovery_power):raise ValueError('Complementary recombination requires the two-state recovery-power law')
    if independent_recovery_activation and (not thermal_recovery or not calendar_quadrature):raise ValueError('Independent recovery activation requires thermal recovery and measured calendar quadrature')
    if warm_pulse and not pulse_exposure:raise ValueError('Warm pulse response requires measured pulse forcing')
    if chain_cutoff and (not dynamic_electrical or coordinate_objective or linearized_cutoff or cutoff_center_seed):
        raise ValueError('Exact chain cutoff needs dynamic observer and cannot use a surrogate objective')
    if dynamic_voltage and (not chain_cutoff or voltage or targets):
        raise ValueError('Direct dynamic voltage requires exact chain cutoff without duplicate coordinate or legacy voltage targets')
    if dynamic_voltage and (not np.isfinite(voltage_scale) or voltage_scale<=0):
        raise ValueError('Positive finite voltage residual scale required')
    if freeze_fresh_capacity_scale and not dynamic_electrical:raise ValueError('Fixed fresh capacity requires independent electrical characterization')
    if initial_reference_boundary and not dynamic_electrical:raise ValueError('Initial age boundary requires measured initial electrical characterization')
    if cell_major_jacobian and (jacobian_workers!=1 or not chain_cutoff):
        raise ValueError('Cell-major derivatives require a serial chain-cutoff fit')
    if jacobian_workers not in (1,2) or (jacobian_workers!=1 and not chain_cutoff):
        raise ValueError('Derivative workers require exact chain cutoff, maximum two')
    if optimizer not in ("least-squares","scaled-lbfgsb","whitened-slsqp","bounded-gn"):raise ValueError("Unknown optimizer")
    if optimizer!="least-squares" and not chain_cutoff:raise ValueError("Scaled optimizer requires the actual chain-cutoff objective")
    output.mkdir(parents=True,exist_ok=False)
    frozen,_=read_profile(SEED)
    start=np.r_[frozen['parameters'],np.log(.003),4.,25.,0.]
    if seed:
        seed_profile=json.loads(seed.read_text());start=np.array(seed_profile['parameters'])
        if seed_profile.get('forcing_arithmetic')=='float64-moments-v1' and not forcing_float64:raise ValueError('Seed requires explicit float64 forcing arithmetic')
        if seed_profile.get('freeze_fresh_capacity_scale') and not freeze_fresh_capacity_scale:raise ValueError('Seed requires explicit fixed fresh capacity scale')
        if seed_profile.get('initial_reference_boundary') and not initial_reference_boundary:raise ValueError('Seed requires explicit measured initial age boundary')
        if seed_profile.get('recombination_complement') and not recombination_complement:raise ValueError('Seed requires explicit complementary recombination law')
        if seed_profile.get('independent_recovery_activation') and not independent_recovery_activation:raise ValueError('Seed requires explicit independent recovery activation')
    if len(start)>31 and not feedback_power:raise ValueError('Extended seed requires explicit feedback-power law')
    # Carry previous physical/observation seed; broaden forcing instead of
    # replacing learned OCV, geometry, initial characterization, or clocks.
    lower=np.array([-12,-12,-9.211,0,-9.21,np.log(.02),3.15,np.log(1),np.log(.005),0,0,0,0,0,0,-16,0,0,-60.])
    upper=np.array([2,5,-1.61,15,0,np.log(20),3.35,np.log(300),np.log(.3),20,20,10,4,60,30,1,15,80,60.])
    active=np.array([0,1,3,4,5,6,9,10,11,12,15,16,17,18])
    if fit_passivation:active=np.r_[active,2]
    if fit_thermal_observation:active=np.r_[active,13,14]
    if thermal_fixation:
        if len(start)==19:start=np.r_[start,20.];start[17]=max(0.,start[17]-20.)
        lower=np.r_[lower,0.];upper=np.r_[upper,80.];active=np.r_[active,19]
    if excursions:
        if not thermal_fixation:raise ValueError('Explicit thermal-fixation parameter layout required')
        if len(start)==20:start=np.r_[start,.5]
        lower=np.r_[lower,0.];upper=np.r_[upper,2.];active=np.r_[active,20]
    if separate_resistance:
        if not excursions:raise ValueError('Explicit extended parameter layout required')
        if len(start)==21:start=np.r_[start,start[11]]
        lower=np.r_[lower,0.];upper=np.r_[upper,20.];active=np.r_[active,21]
    if recovery_power:
        if not separate_resistance:raise ValueError('Explicit extended parameter layout required')
        if len(start)==22:start=np.r_[start,2.]
        lower=np.r_[lower,0.];upper=np.r_[upper,40.];active=np.r_[active,22]
    if structural_feedback or calendar_feedback:
        if not recovery_power:raise ValueError('Explicit extended parameter layout required')
        if len(start)==23:start=np.r_[start,1.]
        lower=np.r_[lower,0.];upper=np.r_[upper,1.]
        if structural_feedback:active=np.r_[active,23]
    if calendar_feedback:
        if not shared_feedback:raise ValueError('Calendar feedback requires its generation branch')
        if len(start)==24:start=np.r_[start,0.]
        lower=np.r_[lower,-10.];upper=np.r_[upper,10.];active=np.r_[active,24]
    if voltage_fixation or age_structured or dual_cycle_temperature:
        if not calendar_feedback:raise ValueError('Voltage fixation requires explicit extended parameter layout')
        if len(start)==25:start=np.r_[start,0.]
        lower=np.r_[lower,0.];upper=np.r_[upper,40.]
        if voltage_fixation:active=np.r_[active,25]
    if age_structured or dual_cycle_temperature:
        if not dynamic_electrical:raise ValueError('Age-structured law requires its explicit dynamic observation')
        if len(start)==26:start=np.r_[start,np.log(30.)]
        lower=np.r_[lower,np.log(.01)];upper=np.r_[upper,np.log(1000.)]
        if age_structured:active=np.r_[active,26]
    if dual_cycle_temperature:
        if len(start)==27:start=np.r_[start,np.log(.1),40.]
        lower=np.r_[lower,-20.,0.];upper=np.r_[upper,5.,100.];active=np.r_[active,27,28]
        lower[18]=0.
    if current_dependent:
        if not dual_cycle_temperature:raise ValueError('Current-dependent law requires explicit extended layout')
        if len(start)==29:start=np.r_[start,0.]
        lower=np.r_[lower,-10.];upper=np.r_[upper,10.];active=np.r_[active,29]
    if labile_capacity:
        if not current_dependent:raise ValueError('Recoverable capacity requires explicit extended layout')
        if len(start)==30:start=np.r_[start,0.]
        lower=np.r_[lower,0.];upper=np.r_[upper,1.];active=np.r_[active,30]
    if feedback_power:
        if not labile_capacity or age_structured:raise ValueError('Free feedback exponent requires two-state extended layout')
        if len(start)==31:start=np.r_[start,2.]
        lower=np.r_[lower,1.];upper=np.r_[upper,6.];active=np.r_[active,31]
    if pulse_exposure:
        if not feedback_power:raise ValueError('Pulse exposure requires explicit extended parameter layout')
        if len(start)==32:start=np.r_[start,0.]
        lower=np.r_[lower,-15.];upper=np.r_[upper,8.];active=np.r_[active,32]
    elif separate_cold_current or independent_recovery_activation:
        # Keep the pulse slot reserved and exactly inactive. Do not silently
        # reinterpret parameter32 from an archived pulse candidate.
        if len(start)==32:start=np.r_[start,0.]
        if start[32]!=0.:raise ValueError('Non-pulse cold-current seed must reserve parameter32 as zero')
        lower=np.r_[lower,-15.];upper=np.r_[upper,8.]
    elif len(start)>32:raise ValueError('Extended seed requires explicit forcing law')
    if separate_cold_current:
        if not feedback_power or not current_dependent:raise ValueError('Separate cold current requires explicit extended two-temperature law')
        if len(start)==33:start=np.r_[start,2.]
        if len(start)!=(35 if independent_recovery_activation and len(start)==35 else 34):raise ValueError('Invalid separate cold-current parameter layout')
        lower=np.r_[lower,0.];upper=np.r_[upper,10.];active=np.r_[active,33]
    elif independent_recovery_activation:
        if len(start)==33:start=np.r_[start,0.]
        if start[33]!=0.:raise ValueError('Inactive separate cold-current slot must be zero')
        lower=np.r_[lower,0.];upper=np.r_[upper,10.]
    if independent_recovery_activation:
        if not feedback_power:raise ValueError('Independent recovery activation requires explicit extended layout')
        if len(start)==34:start=np.r_[start,start[19]]
        if len(start)!=35:raise ValueError('Invalid independent recovery activation layout')
        lower=np.r_[lower,0.];upper=np.r_[upper,100.];active=np.r_[active,34]
    if active_only is not None:
        if not active_only or len(set(active_only))!=len(active_only) or not set(active_only)<=set(active):
            raise ValueError('Active subset must contain distinct already-free coefficients')
        active=np.array(active_only)
    # Earlier searches repeatedly hit artificial kinetic search bounds. These
    # are finite-stock rates, not material/energy inventory constraints.
    upper[0]=6.;upper[1]=10.;upper[5]=np.log(60.)
    upper[16]=calendar_voltage_limit
    # Keep rate normalization free when steepening the existing potential law.
    # This is an explicit search range, not a material inventory constraint.
    lower[15]=-16.-.5*(calendar_voltage_limit-15.)
    if age_transport_law in ('linear','depletion'):
        if not dynamic_electrical:raise ValueError('Linear age excess requires dynamic observer')
        upper[9:11]=age_transport_limit;upper[11]=40.
        if separate_resistance:upper[21]=40.
    # Initial transport is characterized independently. Temperature response
    # starts from the inherited seed and may be reidentified explicitly.
    from .mapped_inputs import MappedInputs
    input_store=MappedInputs(output) if mapped_inputs else None
    def retain(case):
        return input_store.map(case) if input_store else case
    cases={c:retain(attach(load(inputs,c),excursions,inputs) if excursions else load(inputs,c)) for c in cells}
    if calendar_quadrature:
        from .ncr_calendar_quadrature import attach as attach_calendar
        for c in cases.values():retain(attach_calendar(c,calendar_quadrature,inputs))
    frozen=dict(frozen,shared_calendar_feedback=shared_feedback,forcing_arithmetic='float64-moments-v1' if forcing_float64 else 'legacy',freeze_fresh_capacity_scale=freeze_fresh_capacity_scale,capacity_loss=capacity_loss,optimizer=optimizer,calendar_voltage_limit=calendar_voltage_limit,age_transport_limit=age_transport_limit,dynamic_voltage=dynamic_voltage,dynamic_voltage_boundary=dynamic_voltage_boundary,independent_recovery_activation=independent_recovery_activation,recombination_complement=recombination_complement,warm_pulse=warm_pulse,separate_cold_current=separate_cold_current,pulse_exposure=bool(pulse_exposure),calendar_quadrature=bool(calendar_quadrature),thermal_recovery=thermal_recovery,initial_reference_boundary=initial_reference_boundary)
    potentials={c.get(k+'_metadata',{}).get('potential_law','terminal') for c in cases.values() for k in ('joint','calendar_joint')}
    if len(potentials)!=1:raise ValueError('Mixed charge/calendar potential boundaries')
    frozen['forcing_potential']=potentials.pop()
    if frozen['forcing_potential']!='terminal':
        identities={c.get(k+'_metadata',{}).get('electrical_sha256') for c in cases.values() for k in ('joint','calendar_joint')}
        if dynamic_electrical is None or identities!={digest(dynamic_electrical)}:raise ValueError('Forcing/circuit electrical identity differs')
        frozen['forcing_electrical_sha256']=digest(dynamic_electrical)
    if current_dependent and any(c.get('joint',{}).get('mean',np.empty((0,0))).shape[1]!=4 for c in cases.values()):
        raise ValueError('Current-dependent law requires four-dimensional measured forcing')
    if any(not training_allowed(cell,c['role'],legacy_fit_plan,fit_extension_plan) for cell,c in cases.items()):raise ValueError('Non-fit cell in objective')
    observer=None
    if dynamic_electrical:
        if fit_thermal_observation or voltage:raise ValueError('Dynamic electrical law is frozen independently')
        from .dynamic_aging_observation import Observation
        from .thermal_charge_diffusion import Circuit
        electrical=json.loads(dynamic_electrical.read_text())
        if initial_reference_boundary or freeze_fresh_capacity_scale:
            if active_only is not None and 6 in active_only:raise ValueError('Measured initial capacity scale cannot be fitted')
            start[6]=electrical['reference_capacity_ah']
            active=active[active!=6]
        observer=Observation(Circuit(output/'electrical-kernel'),electrical,age_transport_law,dynamic_voltage_boundary)
        if chain_cutoff:observer.cache_limit=8192
        start[7]=np.log(electrical.get('reference_tau_25_s',np.median([c['tau_25_s'] for c in electrical['cells'].values()])))
        start[8]=np.log(electrical.get('reference_r_25_ohm',np.median([c['r_25_ohm'] for c in electrical['cells'].values()])))
        start[13]=electrical['theta_tau'];start[14]=electrical['theta_r']
        frozen=dict(frozen,dynamic_electrical=electrical,age_transport_law=age_transport_law,age_structured=age_structured,dual_cycle_temperature=dual_cycle_temperature,current_dependent=current_dependent,labile_capacity=labile_capacity)
        for case in cases.values():retain(observer.attach(case))
        if pulse_exposure:
            from .ncr_pulse_exposure import attach as attach_pulse
            for case in cases.values():retain(attach_pulse(case,pulse_exposure,inputs,electrical))
            potentials={case['pulse_metadata'].get('potential_law','terminal') for case in cases.values()}
            if len(potentials)!=1:raise ValueError('Mixed pulse potential laws')
            frozen['pulse_potential']=potentials.pop()
            depths={case['pulse_metadata'].get('charge_depth',False) for case in cases.values()}
            if len(depths)!=1:raise ValueError('Mixed pulse charge-depth laws')
            frozen['pulse_charge_depth']=depths.pop()
            load_modes={case['pulse_metadata'].get('discharge_loaded',False) for case in cases.values()}
            if len(load_modes)!=1:raise ValueError('Mixed pulse loading laws')
            frozen['pulse_discharge_loaded']=load_modes.pop()
            for key,default in (('clock','reference-transport'),('threshold_a',0.)):
                values={case['pulse_metadata'].get(key,default) for case in cases.values()}
                if len(values)!=1:raise ValueError('Mixed pulse clock/threshold inputs')
                frozen['pulse_'+key]=values.pop()
                if seed and seed_profile.get('pulse_'+key,frozen['pulse_'+key])!=frozen['pulse_'+key]:raise ValueError('Pulse clock/threshold differs from explicit seed')
            if seed and seed_profile.get('pulse_discharge_loaded',frozen['pulse_discharge_loaded'])!=frozen['pulse_discharge_loaded']:raise ValueError('Pulse loading differs from explicit seed hypothesis')
            if seed and seed_profile.get('pulse_charge_depth',frozen['pulse_charge_depth'])!=frozen['pulse_charge_depth']:raise ValueError('Pulse charge depth differs from explicit seed hypothesis')
            if seed and seed_profile.get('pulse_potential',frozen['pulse_potential'])!=frozen['pulse_potential']:raise ValueError('Pulse potential differs from explicit seed hypothesis')
    guard_plan = json.loads(numerical_guard.read_text()) if numerical_guard else None
    fine_cases = {}
    guard_identity = {}
    if guard_plan:
        if not (chain_cutoff and observer and excursions and calendar_quadrature and pulse_exposure):
            raise ValueError('Numerical guard requires the complete dynamic own-cutoff forcing')
        if not guard_plan['cells'] or not set(guard_plan['cells']).issubset(cases):
            raise ValueError('Numerical guard must name fitted physical cells')
        fine_inputs = Path(guard_plan['inputs'])
        for cell in guard_plan['cells']:
            case = attach(load(fine_inputs, cell), Path(guard_plan['excursions']), fine_inputs)
            attach_calendar(case, Path(guard_plan['calendar']), fine_inputs)
            observer.attach(case)
            attach_pulse(case, Path(guard_plan['pulse']), fine_inputs, electrical)
            if case['observations'] != cases[cell]['observations']:
                raise ValueError('Numerical guard changed observation identity')
            fine_cases[cell] = retain(case)
            guard_identity[cell] = {str(Path(guard_plan[k])/(cell+suffix)): digest(Path(guard_plan[k])/(cell+suffix))
                                    for k in ('inputs', 'excursions', 'calendar', 'pulse') for suffix in ('.json', '.npz')}
        del case
    if coordinate_objective and not (observer and targets):raise ValueError('Coordinate objective requires dynamic electrical targets')
    if linearized_cutoff and not coordinate_objective:raise ValueError('Local cutoff model requires coordinate objective')
    if cutoff_center_seed and not linearized_cutoff:raise ValueError('Seed-centered cutoff requires local cutoff objective')
    source=output/'source';source.mkdir()
    for name in ('mixed_radix.py','forcing_guard.py','thermal_maturation_sensitivity.py','thermal_sensitivity_kernel.cpp','joint_exposure_derivative.py','implicit_coordinate.py','capacity_fit_loss.py','standard_capacity_trend.py','ncr_thermal_fit.py','mapped_inputs.py','block_difference.py','scaled_optimizer.py','electrical_potential.py','ncr_aging_split.py','bounded_difference.py','fork_difference.py','admissible_fit.py','ncr_thermal_inputs.py','thermal_maturation.py','thermal_maturation_kernel.cpp','age_structured_kernel.inc','diffusion_aging_observation.py','charge_diffusion.py','ncr_aging_voltage.py','ncr_charge_excursions.py','ncr_calendar_quadrature.py','ncr_pulse_exposure.py','transient_load.py','causal_excursion.py','cutoff_chain.py'):
        shutil.copyfile(Path(__file__).with_name(name),source/name)
    if observer:
        for name in ('dynamic_aging_observation.py','dynamic_charge_observation.py','thermal_charge_diffusion.py','thermal_charge_diffusion.cpp','ncr_diffusion_fit.py','ncr_diffusion_data.py','controlled_voltage.py'):
            shutil.copyfile(Path(__file__).with_name(name),source/name)
    if dynamic_voltage:
        for name in ('residual_chain.py',):
            shutil.copyfile(Path(__file__).with_name(name),source/name)
    input_identity={}
    for cell in cells:
        paths=[inputs/(cell+'.json'),inputs/(cell+'.npz')]
        if excursions:paths.extend([excursions/(cell+'.json'),excursions/(cell+'.npz')])
        if targets:paths.append(targets/(cell+'.json'))
        if calendar_quadrature:paths.extend([calendar_quadrature/(cell+'.json'),calendar_quadrature/(cell+'.npz')])
        if pulse_exposure:paths.extend([pulse_exposure/(cell+'.json'),pulse_exposure/(cell+'.npz')])
        input_identity[cell]={str(path):digest(path) for path in paths}
    save(output/'plan.json',dict(numerical_guard=guard_plan,numerical_guard_identity=guard_identity,forcing_arithmetic=frozen['forcing_arithmetic'],variational_jacobian=variational_jacobian,stop_at_capacity_rmse=stop_at_capacity_rmse,capacity_coordinate_cell=capacity_coordinate_cell,search_metric=search_metric,freeze_fresh_capacity_scale=freeze_fresh_capacity_scale,capacity_loss=capacity_loss,kinetic_difference_step=kinetic_difference_step,jacobian_refresh_interval=jacobian_refresh_interval,cell_major_jacobian=cell_major_jacobian,mapped_inputs=mapped_inputs,mapped_input_bytes=input_store.bytes if input_store else 0,optimizer=optimizer,calendar_voltage_limit=calendar_voltage_limit,age_transport_limit=age_transport_limit,seed=str(seed or SEED),seed_sha256=digest(seed or SEED),fit=cells,checks=list(checks),
        forcing_potential=frozen['forcing_potential'],forcing_electrical_sha256=frozen.get('forcing_electrical_sha256'),recombination_complement=recombination_complement,independent_recovery_activation=independent_recovery_activation,
        dynamic_voltage=dynamic_voltage,dynamic_voltage_boundary=dynamic_voltage_boundary,voltage_observation_scope=('Model own cutoff then rest on original observation clock; measured T conditional boundary' if dynamic_voltage_boundary!='forced-source' else 'Measured source CC/rest; distinct from free own-cutoff trajectory') if dynamic_voltage else None,
        warm_pulse=warm_pulse,separate_cold_current=separate_cold_current,initial_reference_boundary=initial_reference_boundary,initial_capacity_scale_frozen=initial_reference_boundary or freeze_fresh_capacity_scale,
        fit_extension_plan=str(fit_extension_plan) if fit_extension_plan else None,fit_extension_sha256=digest(fit_extension_plan) if fit_extension_plan else None,
        pulse_exposure=str(pulse_exposure) if pulse_exposure else None,
        jacobian_workers=jacobian_workers,feedback_power=feedback_power,chain_cutoff=chain_cutoff,thermal_recovery=thermal_recovery,calendar_quadrature=str(calendar_quadrature) if calendar_quadrature else None,labile_capacity=labile_capacity,cutoff_center_seed=cutoff_center_seed,current_dependent=current_dependent,dual_cycle_temperature=dual_cycle_temperature,age_structured=age_structured,voltage_fixation=voltage_fixation,age_transport_law=age_transport_law,linearized_cutoff=linearized_cutoff,fit_passivation=fit_passivation,coordinate_objective=coordinate_objective,dynamic_electrical=str(dynamic_electrical) if dynamic_electrical else None,
        dynamic_electrical_sha256=digest(dynamic_electrical) if dynamic_electrical else None,
        input_identity=input_identity,legacy_fit_plan=str(legacy_fit_plan) if legacy_fit_plan else None,legacy_fit_sha256=digest(legacy_fit_plan) if legacy_fit_plan else None,publisher_roles={cell:c['role'] for cell,c in cases.items()},
        fit_thermal_observation=fit_thermal_observation,calendar_feedback=calendar_feedback,structural_feedback=structural_feedback,lower_bounds=lower.tolist(),upper_bounds=upper.tolist(),recovery_power_fit=recovery_power,voltage_precutoff=voltage_precutoff,target_weight=target_weight,voltage_scale=voltage_scale,tolerance_priority=tolerance_priority,separate_resistance=separate_resistance,excursions=str(excursions) if excursions else None,thermal_fixation=thermal_fixation,conditional_targets=str(targets) if targets else None,shared_calendar_feedback=shared_feedback,voltage_constraints=voltage,fit_repeats=[0],withheld_repeats=[1],final_opened=False,active_parameters=active.tolist(),inputs=str(inputs),
        native_installed=False,law='Inherited P/L recovery; nonsingular finite-stock generation; measured thermal cycling and calendar exposure',
        scope='Conditional measured temperature and pre-discharge rest voltage; gap boundary assumptions in each input; no autonomous lifetime thermal qualification'))
    simulator=Simulator(output/'kernel',shared_calendar_feedback=shared_feedback,age_structured=age_structured,thermal_recovery=thermal_recovery,initial_reference_boundary=initial_reference_boundary,recombination_complement=recombination_complement);cache=OrderedDict();calls=0;started=time.monotonic();last=started-30;best=np.inf
    status=dict(kind='calendar_capacity',model='panasonic-ncr18650b',run=output.name,status='running',stage='Shared thermal/calendar maturation fit',
                cases=[],holdout='Second repeats and other physical cells excluded; final cells sealed',start=1,starts=1)
    if structural_feedback and 23 not in active and start[23]==0.:
        status['assessment']='Candidate: recalibrating persistent-only feedback; the initial curve is not an accepted fit.'
    save(output/'status.json',status)
    if live_monitor:
        live=Path('data/calibration/model-electrical-live/status.json');temp=live.with_suffix('.new');temp.unlink(missing_ok=True)
        temp.symlink_to((output/'status.json').resolve());temp.replace(live)
    masks={cell:np.array([r['repeat']==0 for r in c['observations']['rows']]) for cell,c in cases.items()}
    y={cell:np.array([r['capacity_ah'] for r in c['observations']['rows']]) for cell,c in cases.items()}
    sensitivity=None
    if variational_jacobian:
        from .thermal_maturation_sensitivity import Sensitivity,observation_jacobian
        sensitivity=Sensitivity(output/'sensitivity-kernel')
    physical=[0,1,2,3,4,5,12,13,15,16,17,18]+([19] if thermal_fixation else [])+([20] if excursions else [])+([22] if recovery_power else [])+([23] if structural_feedback else [])+([24] if calendar_feedback else [])+([25] if voltage_fixation else [])
    if age_structured:physical.append(26)
    if dual_cycle_temperature:physical.extend([27,28])
    if current_dependent:physical.append(29)
    if feedback_power:physical.append(31)
    if pulse_exposure:physical.append(32)
    if separate_cold_current:physical.append(33)
    if independent_recovery_activation:physical.append(34)
    voltage_data={}
    if voltage:
        for cell,c in cases.items():
            voltage_data[cell]=prepare_voltage(c);save(output/(cell+'-voltage.json'),voltage_data[cell])
    target_data={};cutoff_linearization={}
    if targets:
        for cell,c in cases.items():
            if observer:
                # Merged target folders contain symlinks to separately
                # characterized cells; inspect each actual producer's plan.
                target_plan=json.loads(((targets/(cell+'.json')).resolve().parent/'plan.json').read_text())
                if target_plan.get('age_temperature_law','fresh-only')!=observer.electrical.get('age_temperature_law','fresh-only'):
                    raise ValueError('Conditional targets use a different aging transport temperature law')
            content=json.loads((targets/(cell+'.json')).read_text())
            rows=content['targets'] if observer else content['rows']
            by_test={r['test']:r for r in rows}
            indices=[i for i,r in enumerate(c['observations']['rows']) if r['repeat']==0 and r['test'] in by_test]
            target_data[cell]=(np.array(indices),np.array([by_test[c['observations']['rows'][i]['test']]['parameters'] for i in indices]))
            if linearized_cutoff:
                from .dynamic_charge_observation import discharge
                slopes=[];values=[]
                centers=target_data[cell][1]
                if cutoff_center_seed:
                    center_state=simulator.history(start,c,frozen)
                    center_positions=np.searchsorted(c['edges'],[c['repeat_rows'][r['reference']]['first_day' if r['repeat']==0 else 'second_day'] for r in c['observations']['rows']])
                    centers=observer.coordinates(start,c,center_state,center_positions)[indices]
                for index,point in zip(indices,centers):
                    row=c['dynamic_rows'][index]
                    def delivered(coordinates):
                        return discharge(observer.circuit,row,coordinates,observer.electrical)['capacity_ah']
                    value=delivered(point);gradient=[]
                    for axis in range(3):
                        # Forward perturbation preserves nonnegative age excess
                        # at fresh references. Only this optimization surrogate
                        # uses a local response; final scores use exact cutoff.
                        step=1e-4*max(1.,abs(point[axis]));shifted=point.copy();shifted[axis]+=step
                        gradient.append((delivered(shifted)-value)/step)
                    slopes.append(gradient);values.append(value)
                cutoff_linearization[cell]=(np.array(values),np.array(slopes),centers)
                if cutoff_center_seed:
                    measured=y[cell][indices];error=np.asarray(values)-measured
                    status['cases'].append(dict(id=cell+'/seed-own-cutoff',split='Fixed seed preview; search in progress',days=[c['repeat_rows'][c['observations']['rows'][i]['reference']]['first_day'] for i in indices],measured_capacity_ah=measured.tolist(),predicted_capacity_ah=values,rmse_fraction=float(np.sqrt(np.mean(error**2))/measured[0])))
                    status['stage']='Preparing first-repeat response; curves show frozen seed only'
                    save(output/'status.json',status)
                save(output/(cell+'-cutoff-linearization.json'),dict(indices=indices,coordinates=centers.tolist(),capacity_ah=values,jacobian=slopes,scope='First-repeat local optimization response; exact replay mandatory'))
    trend_cache=OrderedDict()
    def predict(p,cell,c):
        key=(cell,tuple(p[physical]))
        if key not in cache:
            state=simulator.history(p,c,frozen)
            positions=np.searchsorted(c['edges'],[c['repeat_rows'][r['reference']]['first_day' if r['repeat']==0 else 'second_day'] for r in c['observations']['rows']])
            if capacity_loss!='legacy':
                trend_cache[key]=sample_state(c,state,c['edges'][positions[0]],c['edges'][positions[-1]])
                if len(trend_cache)>len(cases)*2:trend_cache.popitem(last=False)
            # Keep endpoints only in cache; no retained million-point copies.
            cache[key]={k:v[positions].copy() for k,v in state.items()}
            if len(cache)>len(cases)*2:cache.popitem(last=False)
        endpoints=cache[key]
        if coordinate_objective or chain_cutoff:
            positions=np.searchsorted(c['edges'],[c['repeat_rows'][r['reference']]['first_day' if r['repeat']==0 else 'second_day'] for r in c['observations']['rows']])
            return dict(parameters=observer.coordinates(p,c,endpoints,positions,True),positions=positions)
        return observe(p,c,frozen,endpoints,endpoint_state=True)
    best_curves=[];best_evaluation=0;capacity_slices={}
    def exact_chain_residual(x,tangents=None,record=True,voltage_tangents=None,selected_cells=None):
        nonlocal calls,last,best,best_curves,best_evaluation
        p=start.copy();p[active]=x;res=[];curves=[]
        if record:save(output/'last-proposal.json',dict(parameters=p.tolist(),scope="Actual objective proposal before integration; may fail"))
        if record and selected_cells is not None:raise ValueError('Recorded objectives must include every fit cell')
        if record and guard_plan:
            checks = check_forcing(simulator, observer, frozen, cases, fine_cases, p,
                                   capacity_grid_limit_ah=guard_plan.get('capacity_grid_limit_ah', .1))
            save(output/'last-numerical-check.json', dict(parameters=p.tolist(), checks=checks,
                 scope='Model-to-model convergence only; no measured capacity residuals used'))
        selected=cases.items() if selected_cells is None else ((cell,cases[cell]) for cell in selected_cells)
        for cell,c in selected:
            coordinates=predict(p,cell,c)['parameters'];indices=np.flatnonzero(masks[cell])
            if dynamic_voltage:
                volts=(np.concatenate([observer.voltage_residual(c,i,coordinates[i]) for i in indices])
                       if voltage_tangents is None else voltage_tangents[cell].apply(coordinates[indices]))
                res.extend(volts/voltage_scale/np.sqrt(len(indices)))
            if targets:
                selected,reference=target_data[cell]
                res.extend((target_weight*(coordinates[selected]-reference)/[.1,.3,.2]/np.sqrt(len(selected))).ravel())
            if tangents is None:
                capacity=np.array([observer.cutoff(c,i,coordinates[i])['capacity_ah'] for i in indices])
            else:capacity=tangents[cell].apply(coordinates[indices])
            error=capacity-y[cell][indices]
            if selected_cells is None:capacity_slices[cell]=slice(len(res),len(res)+len(error))
            res.extend(capacity_residual(error,law=capacity_loss,tolerance_priority=tolerance_priority))
            if record:
                curves.append(dict(id=cell+'/'+c['protocol']+'/first-repeat-exact',split='training; actual own cutoff',days=[c['repeat_rows'][c['observations']['rows'][i]['reference']]['first_day'] for i in indices],measured_capacity_ah=y[cell][indices].tolist(),predicted_capacity_ah=capacity.tolist(),rmse_fraction=float(np.sqrt(np.mean(error**2))/y[cell][indices][0])))
        if record:
            calls+=1;score=float(np.linalg.norm(res))
            improved=score<best
            if improved:
                if capacity_loss!='legacy':
                    for row,(cell,c) in zip(curves,cases.items()):
                        positions,states=trend_cache[(cell,tuple(p[physical]))]
                        row.update(standard_curve(observer,p,c,positions,states))
                best_curves=curves;best_evaluation=calls
                best=score;save(output/'best.json',dict(parameters=p.tolist(),score=score,evaluations=calls,scope='Actual physical-cutoff objective; candidate, not independently qualified'))
            if improved or time.monotonic()-last>=20:
                description=(capacity_loss+' / ' if capacity_loss!='legacy' else '')+'Own cutoff + '+dynamic_voltage_boundary+' voltage' if dynamic_voltage else 'Exact own-cutoff objective'
                last=time.monotonic();status.update(stage=f'{description}; best residual {best:.4g}, proposal {score:.4g}; showing best evaluation {best_evaluation}',cases=best_curves,evaluations=calls,best_evaluation=best_evaluation,wall_s=last-started)
                save(output/'status.json',status);print(calls,round(last-started,1),score,flush=True)
        return np.asarray(res)

    def exact_chain_jacobian(x,coordinate_map=None):
        from .cutoff_chain import CutoffTangent
        derivative_started=time.monotonic();progress_at=derivative_started-10
        def progress(stage,force=False):
            nonlocal progress_at
            now=time.monotonic()
            if force or now-progress_at>=10:
                status.update(stage=stage+'; best residual '+format(best,'.5g'),
                              wall_s=now-started,evaluations=calls,best_evaluation=best_evaluation)
                save(output/'status.json',status);progress_at=now
        progress('Building numerical search derivative; physical objective unchanged',True)
        decode=(lambda point:point) if coordinate_map is None else coordinate_map.decode
        physical=decode(x)
        search_lower=lower[active] if coordinate_map is None else coordinate_map.search_lower
        search_upper=upper[active] if coordinate_map is None else coordinate_map.search_upper
        p=start.copy();p[active]=physical;tangents={};voltage_tangents={}
        for number,(cell,c) in enumerate(cases.items(),1):
            indices=np.flatnonzero(masks[cell]);coordinates=predict(p,cell,c)['parameters'][indices]
            tangents[cell]=CutoffTangent.build(coordinates,lambda j,par:observer.cutoff(c,indices[j],par)['capacity_ah'],second_order=True)
            if dynamic_voltage:
                from .residual_chain import ResidualTangent
                voltage_tangents[cell]=ResidualTangent.build(coordinates,lambda j,par:observer.voltage_residual(c,indices[j],par),
                    relative_step=1e-7 if dynamic_voltage_boundary!='forced-source' else 1e-5)
            progress(f'Cutoff/voltage derivative {number}/{len(cases)}')
        observation_elapsed=time.monotonic()-derivative_started
        # Only this derivative uses a local tangent. Trial acceptance and the
        # recorded best always use the true event-based objective above.
        from .fork_difference import evaluate
        if sensitivity is not None:
            blocks=[];anchor_gradient=None
            for number,(cell,c) in enumerate(cases.items(),1):
                indices=np.flatnonzero(masks[cell]);rows=c['observations']['rows']
                all_positions=np.searchsorted(c['edges'],[c['repeat_rows'][r['reference']]['first_day' if r['repeat']==0 else 'second_day'] for r in rows])
                unique,order=np.unique(all_positions[indices],return_inverse=True)
                history=sensitivity.history(p,c,frozen,active,unique)[order]
                coordinates,coordinate_jac=observation_jacobian(p,c,electrical,active,history)
                center=tangents[cell].centers
                if np.max(abs(coordinates-center)/np.maximum(1.,abs(center)))>1e-5:
                    raise ValueError('Variational and objective histories disagree at the Jacobian center')
                if dynamic_voltage:
                    blocks.append(np.concatenate([slope.T@jac for slope,jac in zip(voltage_tangents[cell].slopes,coordinate_jac)])/voltage_scale/np.sqrt(len(indices)))
                capacity_jac=np.einsum('ni,nij->nj',tangents[cell].slopes,coordinate_jac)
                blocks.append(capacity_jac/(.1*np.sqrt(len(indices))))
                if cell==capacity_coordinate_cell:anchor_gradient=capacity_jac.mean(axis=0)
                progress(f'Finite-stock sensitivity {number}/{len(cases)}')
            derivative=np.vstack(blocks)
            if coordinate_map is not None:
                derivative=coordinate_map.transform_jacobian(derivative,anchor_gradient)
        elif cell_major_jacobian:
            from .block_difference import evaluate as evaluate_blocks
            blocks=(lambda shifted,cell=cell:exact_chain_residual(decode(shifted),tangents,False,voltage_tangents,[cell]) for cell in cases)
            derivative=evaluate_blocks(blocks,x,search_lower,search_upper,relative_step=kinetic_difference_step)
        else:
            derivative=evaluate(lambda shifted:exact_chain_residual(decode(shifted),tangents,False,voltage_tangents),x,search_lower,search_upper,workers=jacobian_workers,relative_step=kinetic_difference_step)
        norms=np.linalg.norm(derivative,axis=0)
        singular=np.linalg.svd(derivative/np.where(norms>0,norms,1.),compute_uv=False)
        residual=exact_chain_residual(physical,tangents,False,voltage_tangents)
        # Preserve the actual local problem for search diagnostics. These are
        # disposable run artifacts, never coefficients or cached trajectories.
        checkpoint=output/'jacobian-checkpoint.tmp.npz'
        np.savez(checkpoint, jacobian=derivative, residual=residual,
                 search_point=x, physical_parameters=p,
                 lower=search_lower, upper=search_upper, active=active,
                 capacity_rows=np.concatenate([np.arange(part.start,part.stop)
                                               for part in capacity_slices.values()]))
        checkpoint.replace(output/'jacobian-checkpoint.npz')
        save(output/'jacobian-diagnostic.json',dict(active_parameters=active.tolist(),
            parameters=p.tolist(),column_norms=norms.tolist(),scaled_singular_values=singular.tolist(),
            method='variational' if sensitivity is not None else 'finite difference',
            wall_s=time.monotonic()-derivative_started,observation_linearization_s=observation_elapsed,
            gradient=(derivative.T@residual).tolist(),capacity_coordinate_cell=capacity_coordinate_cell,
            scope='Local optimization identifiability diagnostic, not experimental validation'))
        return derivative

    def objective(x):
        nonlocal calls,last,best
        if chain_cutoff:return exact_chain_residual(x)
        p=start.copy();p[active]=x;res=[];curves=[]
        for cell,c in cases.items():
            predicted=predict(p,cell,c);mask=masks[cell]
            if voltage:res.extend(voltage_residual(voltage_data[cell],c,predicted,frozen['common'],voltage_scale,voltage_precutoff)[0])
            if targets:
                indices,coordinates=target_data[cell]
                res.extend((target_weight*(predicted['parameters'][indices]-coordinates)/[.1,.3,.2]/np.sqrt(len(indices))).ravel())
            if coordinate_objective:
                if linearized_cutoff:
                    values,slopes,centers=cutoff_linearization[cell]
                    approximation=values+np.sum(slopes*(predicted['parameters'][indices]-centers),axis=1)
                    error=approximation-y[cell][indices]
                    normalized=error/.1
                    if tolerance_priority:normalized=normalized*np.sqrt(1+normalized**2)
                    res.extend(normalized/np.sqrt(len(indices)))
                    res.extend(.35*np.diff(error)/.1/np.sqrt(max(1,len(indices)-1)))
                # Conditional coordinates are intermediate targets. Never draw
                # chemical stock as delivered capacity in the UI.
                continue
            prediction=predicted['capacity_ah'];error=prediction[mask]-y[cell][mask]
            normalized=error/.1
            if tolerance_priority:normalized=normalized*np.sqrt(1+normalized**2)
            res.extend(normalized/np.sqrt(mask.sum()))
            # Shape matters, but differences are correlated, not extra data.
            res.extend(.35*np.diff(error)/.1/np.sqrt(max(1,mask.sum()-1)))
            rows=[r for r,m in zip(c['observations']['rows'],mask) if m]
            curves.append(dict(id=cell+'/'+c['protocol']+'/first-repeat',split='training',days=[c['repeat_rows'][r['reference']]['first_day'] for r in rows],
                               measured_capacity_ah=y[cell][mask].tolist(),predicted_capacity_ah=prediction[mask].tolist(),rmse_fraction=float(np.sqrt(np.mean(error**2))/y[cell][mask][0])))
        calls+=1;score=float(np.linalg.norm(res))
        if score<best:
            best=score;save(output/'best.json',dict(parameters=p.tolist(),score=score,evaluations=calls,scope='Best objective candidate, not independently qualified'))
        if time.monotonic()-last>=20:
            last=time.monotonic();status.update(stage=f'Shared calendar/cycle law: {len(cases)} fit cells, residual {score:.4g}'+(' (curves: frozen seed only; exact candidate replay follows)' if coordinate_objective else ''),cases=curves if curves else status.get('cases',[]),evaluations=calls,wall_s=last-started)
            save(output/'status.json',status);print(calls,round(last-started,1),score,flush=True)
        return res
    from .admissible_fit import AdmissibleResidual
    from .dynamic_aging_observation import DepletedTransportError
    from .forcing_guard import NumericalQualificationError, check as check_forcing
    rejected=[]
    def reject_trial(x,error):
        proposal=start.copy();proposal[active]=x
        rejected.append(dict(parameters=proposal.tolist(),reason=str(error),error_type=type(error).__name__,numerical_checks=getattr(error,'report',None),action='Rejected unevaluated proposal; no state clamp, no fitted score'))
        save(output/'rejected-proposals.json',rejected)
    rejectable=(DepletedTransportError,IntegrationLimitError,NumericalQualificationError)
    guarded=AdmissibleResidual(objective,rejectable,reject_trial)
    accepted_steps=[]
    def record_step(point,details):
        accepted_steps.append(dict(details,search_parameters=point.tolist()))
        save(output/'optimizer-progress.json',dict(steps=accepted_steps,
             coordinate='implicit mean capacity' if capacity_coordinate_cell else 'physical active coefficients',
             scope='Accepted true-objective steps; not experimental qualification'))
    def capacity_target(point,errors):
        if stop_at_capacity_rmse is None:return False
        count=sum(part.stop-part.start for part in capacity_slices.values())
        total=sum(.01*(part.stop-part.start)*float(errors[part]@errors[part]) for part in capacity_slices.values())
        return count>0 and total/count<=stop_at_capacity_rmse**2
    if capacity_coordinate_cell:
        from .implicit_coordinate import ImplicitCoordinate,CoordinateDomainError
        from .scaled_optimizer import minimize_bounded_residual
        if capacity_coordinate_cell not in cells or 1 not in active:
            raise ValueError('Capacity search coordinate requires a training cell and free kinetic coefficient1')
        anchor_case=cases[capacity_coordinate_cell];anchor_indices=np.flatnonzero(masks[capacity_coordinate_cell])
        def anchor(x):
            p=start.copy();p[active]=x
            coordinates=predict(p,capacity_coordinate_cell,anchor_case)['parameters']
            return float(np.mean([observer.cutoff(anchor_case,i,coordinates[i])['capacity_ah'] for i in anchor_indices]))
        axis=int(np.flatnonzero(active==1)[0])
        maximum_q=upper[6]*electrical['cells'][capacity_coordinate_cell]['capacity_ah']/electrical['reference_capacity_ah']
        transformed=ImplicitCoordinate(anchor,start[active],lower[active],upper[active],axis,(0.,maximum_q),domain_exceptions=rejectable)
        def transformed_jacobian(x):
            # Difference resolved physical trajectories in the new coordinates
            # directly; subtracting million-scale old Jacobian columns loses
            # the weak directions we are trying to resolve.
            return exact_chain_jacobian(x,transformed)
        rejected_coordinates=[]
        def reject_coordinate(x,error):
            # Inversion can fail before a physical proposal exists. Do not
            # mislabel observable coordinates as material coefficients.
            rejected_coordinates.append(dict(search_parameters=x.tolist(),
                reason=str(error),error_type=type(error).__name__,
                numerical_checks=getattr(error,'report',None),
                action='Rejected search coordinate; no state or output correction'))
            save(output/'rejected-search-coordinates.json',rejected_coordinates)
        opt=minimize_bounded_residual(lambda x:objective(transformed.decode(x)),transformed_jacobian,
            transformed.start,transformed.search_lower,transformed.search_upper,max_steps=max_nfev,
            domain_exceptions=rejectable+(CoordinateDomainError,),on_reject=reject_coordinate,refresh_interval=jacobian_refresh_interval,parameter_metric=search_metric,stop_when=capacity_target,on_step=record_step)
        search_x=opt.x.copy();opt.x=transformed.decode(search_x)
        opt.optimality_scope='Projected gradient in implicit mean-capacity search coordinates; physical loss unchanged'
        opt.active_mask=np.where(opt.x-lower[active]<=1e-8*np.maximum(1.,abs(lower[active])),-1,
                                np.where(upper[active]-opt.x<=1e-8*np.maximum(1.,abs(upper[active])),1,0))
        save(output/'capacity-coordinate.json',dict(cell=capacity_coordinate_cell,physical_parameter=1,
            search_parameters=search_x.tolist(),physical_parameters=opt.x.tolist(),
            inversion_accuracy_ah=transformed.accuracy,scope='Free model-mean coordinate, not an imposed measurement; original physical loss and coefficient bounds'))
    elif optimizer!='least-squares':
        from .scaled_optimizer import minimize_residual,minimize_whitened_residual,minimize_bounded_residual
        search={'scaled-lbfgsb':minimize_residual,'whitened-slsqp':minimize_whitened_residual,'bounded-gn':minimize_bounded_residual}[optimizer]
        opt=search(objective,exact_chain_jacobian,start[active],lower[active],upper[active],
            max_steps=max_nfev,domain_exceptions=rejectable,on_reject=reject_trial,
            **(dict(refresh_interval=jacobian_refresh_interval,parameter_metric=search_metric,stop_when=capacity_target,on_step=record_step) if optimizer=="bounded-gn" else {}))
    else:
        opt=least_squares(guarded,start[active],jac=exact_chain_jacobian if chain_cutoff else jacobian(objective,lower[active],upper[active]),bounds=(lower[active],upper[active]),max_nfev=max_nfev,x_scale='jac',ftol=3e-5,xtol=1e-7,gtol=1e-6)
    p=start.copy();p[active]=opt.x
    save(output/'optimizer.json',dict(method=optimizer,success=bool(opt.success),message=opt.message,
        cost=float(opt.cost),optimality=float(opt.optimality),optimality_scope=getattr(opt,'optimality_scope','Projected gradient'),nfev=int(opt.nfev),
        active_parameters=active.tolist(),active_mask=opt.active_mask.tolist(),step_history=getattr(opt,'step_history',[])))
    save(output/'frozen-candidate.json',dict(frozen,fit_cells=list(cells),parameters=p.tolist(),success=bool(opt.success),cost=float(opt.cost),message=opt.message,nfev=opt.nfev,component='thermal_calendar_maturation',structural_feedback_exponent=float(p[31]) if len(p)>31 else 2.,calendar_feedback_multiplier=float(np.exp(p[24])) if len(p)>24 else 1.,labile_feedback=float(p[23]) if len(p)>23 else 1.,recovery_power=float(p[22]) if recovery_power else 2.,labile_resistance_coefficient=float(p[21]) if separate_resistance else None,charge_excursion=bool(excursions),thermal_fixation=thermal_fixation,shared_calendar_feedback=shared_feedback,native_installed=False))
    reports=[];curves=[]
    for cell in list(cells)+list(checks):
        c=cases.get(cell)
        if c is None:
            c=attach(load(inputs,cell),excursions,inputs) if excursions else load(inputs,cell)
            if observer:observer.attach(c)
            if pulse_exposure:attach_pulse(c,pulse_exposure,inputs,electrical)
            if calendar_quadrature:attach_calendar(c,calendar_quadrature,inputs)
        if c['role']=='final_validation':raise ValueError('Sealed cell')
        state=simulator.history(p,c,frozen,tolerance=1e-10);pred=observe(p,c,frozen,state)
        voltage_audit=voltage_residual(voltage_data[cell],c,pred,frozen['common'])[1] if voltage and cell in voltage_data else None
        if observer:voltage_audit=observer.audit_voltage(c,pred['parameters'])
        rows=c['observations']['rows'];actual=np.array([r['capacity_ah'] for r in rows]);error=pred['capacity_ah']-actual
        report=dict(cell=cell,protocol=c['protocol'],role='fit' if cell in cells else c['role'],repository_role=c['role'],voltage=voltage_audit,ledger=dict(minimum_stock=float(min(state['available'].min(),state['labile'].min())),persistent_monotone=bool(np.all(np.diff(state['persistent'])>=0))),predictions=[])
        if observer and dynamic_voltage_boundary!='forced-source':
            report['controlled_voltage']=observer.audit_controlled_voltage(c,pred['parameters'])
        if 'mature' in state:
            report['ledger'].update(minimum_young=float(state['young'].min()),minimum_mature=float(state['mature'].min()),
                irreversible_monotone=bool(np.all(np.diff(state['persistent']+state['mature'])>=-1e-14)))
        for j,r in enumerate(rows):report['predictions'].append(dict(r,predicted_capacity_ah=float(pred['capacity_ah'][j]),error_ah=float(error[j]),day=float(c['edges'][pred['positions'][j]]),event=str(pred['event'][j])))
        for repeat in (0,1):
            mask=np.array([r['repeat']==repeat for r in rows]);e=error[mask]
            report['first' if repeat==0 else 'second']=dict(points=int(mask.sum()),rmse_ah=float(np.sqrt(np.mean(e*e))),max_abs_ah=float(max(abs(e))),within_tolerance=int(np.count_nonzero(abs(e)<=.1)))
            curves.append(dict(id=cell+'/'+c['protocol']+f'/repeat{repeat}',split='fit' if cell in cells and repeat==0 else 'development check',days=c['edges'][pred['positions'][mask]].tolist(),measured_capacity_ah=actual[mask].tolist(),predicted_capacity_ah=pred['capacity_ah'][mask].tolist(),rmse_fraction=float(np.sqrt(np.mean(e*e))/actual[mask][0])))
        if capacity_loss!='legacy':
            positions,states=sample_state(c,state,c['edges'][pred['positions'][0]],c['edges'][pred['positions'][-1]])
            trend=standard_curve(observer,p,c,positions,states)
            for row in curves[-2:]:row.update(trend)
        reports.append(report);print(cell,report['second'],flush=True)
    save(output/'report.json',reports)
    status.update(status='complete; candidate, transfer under assessment',stage='Shared multi-regime law; frozen second repeats and cell checks',cases=curves,evaluations=calls,wall_s=time.monotonic()-started)
    save(output/'status.json',status)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--cells', nargs='+', required=True)
    parser.add_argument('--checks', nargs='*', default=[])
    for name in ('seed', 'targets', 'excursions', 'legacy-fit-plan','dynamic-electrical','calendar-quadrature','fit-extension-plan','pulse-exposure','numerical-guard'):
        parser.add_argument('--'+name, type=Path)
    parser.add_argument('--age-transport-limit',type=float,default=400.)
    parser.add_argument('--calendar-voltage-limit',type=float,default=15.)
    parser.add_argument('--optimizer',choices=('least-squares','scaled-lbfgsb','whitened-slsqp','bounded-gn'),default='least-squares')
    parser.add_argument('--max-nfev', type=int, default=200)
    parser.add_argument('--search-metric',choices=('columns','bounds'),default='columns')
    parser.add_argument('--capacity-coordinate-cell')
    parser.add_argument('--stop-at-capacity-rmse',type=float)
    parser.add_argument('--capacity-loss',choices=('legacy','soft-l1-v1','mean-square-v1'),default='legacy')
    parser.add_argument('--kinetic-difference-step',type=float,default=1e-5)
    parser.add_argument('--jacobian-refresh-interval',type=int,default=1)
    parser.add_argument('--jacobian-workers',type=int,choices=(1,2),default=1)
    parser.add_argument('--target-weight', type=float, default=1.)
    parser.add_argument('--voltage-scale', type=float, default=.06)
    parser.add_argument('--dynamic-voltage-boundary',choices=('forced-source','own-cutoff','own-cutoff-overlap'),default='forced-source')
    parser.add_argument('--age-transport-law',choices=('exponential','linear','depletion'),default='exponential')
    parser.add_argument('--active-only',nargs='+',type=int)
    parser.add_argument('--no-live',dest='live_monitor',action='store_false')
    for name in (
        'forcing-float64', 'variational-jacobian', 'freeze-fresh-capacity-scale', 'cell-major-jacobian', 'mapped-inputs', 'voltage', 'shared-feedback', 'thermal-fixation', 'separate-resistance',
        'tolerance-priority', 'recovery-power', 'voltage-precutoff','recombination-complement','independent-recovery-activation','dynamic-voltage',
        'structural-feedback', 'calendar-feedback', 'fit-thermal-observation','coordinate-objective','fit-passivation','linearized-cutoff','voltage-fixation','age-structured','dual-cycle-temperature','current-dependent','cutoff-center-seed','labile-capacity','thermal-recovery','chain-cutoff','feedback-power','initial-reference-boundary','separate-cold-current','warm-pulse',
    ):
        parser.add_argument('--'+name, action='store_true')
    arguments=vars(parser.parse_args());existed=arguments['output'].exists()
    try:
        run(**arguments)
    except BaseException as error:
        if not existed and arguments['output'].exists():
            status_path=arguments['output']/'status.json'
            status=json.loads(status_path.read_text()) if status_path.exists() else dict(kind='calendar_capacity',run=arguments['output'].name,cases=[])
            status.update(status='interrupted; prefix preserved' if isinstance(error,KeyboardInterrupt) else 'failed; prefix preserved',stage=type(error).__name__+': '+str(error))
            save(status_path,status)
        raise
