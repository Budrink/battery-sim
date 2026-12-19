#pragma once

// Layer 1 (Contract & Domain Specs): Chemistry, thermal runaway (R1/R2),
// volatile evaporation/condensation, and residue oxidation specifications.

#include "battery_native/model/types.hpp"

#include <cstdint>

namespace battery {

// Effective one-reaction closure, NOT a chemistry-specific reaction mechanism.
struct ReactionKinetics {
    double reference_temperature_k = 500.;
    double rate_at_reference_per_s = .1; // at activation_damage
    double activation_energy_j_per_mol = 60000.;
    double activation_damage = .2;
    double damage_sensitivity = 2.;
    double damage_per_conversion = 1.;
    double quench_rate_per_s = 1e-5; // reporting threshold only; does not stop chemistry
    double max_fraction_per_step = .02;
    double max_temperature_rise_per_step_k = 2.;
};

struct ReactionStructure {
    bool enabled = false;
    double active_factor[3]{1., 1., 1.};
    double residue_factor[3]{1., 1., 1.};
    double activity_rate_per_s = .1;
};

// Energy-only, unresolved discharge to OUTSIDE the modeled thermal domain.
// A named, declared vent port is mandatory. Not a pressure/jet/mass solver.
struct EnergyOutletLaw {
    bool enabled = false;
    double opening_start_conversion = 0.;
    double opening_end_conversion = .1;
    double closure_start_conversion = 1.; // 1/1 disables closure
    double closure_end_conversion = 1.;
    double heat_fraction = 0.;
    double ejected_energy_per_released_energy = 0.;
};

struct RunawayPulse {
    RunawayProfile profile = RunawayProfile::ConstantPower;
    double fast_fraction = 0.8;
    double tail_time_s = 30.0;
};

// R1: heat-neutral aging; R2: exothermic decomposition; R3: gas combustion.
// Chemical and sensible inventories share the gas reference temperature.
struct VolatileLaw {
    // Separate, initially condensed inventory within the measured inert mass.
    // Zero mass disables this module. All coefficients are explicit priors.
    double initial_mass_kg = 0., liquid_cp = 1800., density_kg_m3 = 1200.;
    double latent_j_per_kg = 500000., boiling_temperature_k = 400.;
    double saturation_reference_pa = 101325., vapor_specific_r = 287.;
    double relaxation_per_s = 10.;
    double chemical_j_per_kg = 0.; // optional fuel reserve, owned by liquid before evaporation
};

struct ResidueOxidationLaw {
    // Opt-in slow O2-limited post-runaway char/residue smoldering in air.
    // Zero rate disables this module; sealed/N2 tests with O2=0 are unaffected.
    double rate_per_s = 0., reference_k = 700., activation_j_per_mol = 80000.;
    double heat_j_per_kg = 0., o2_per_kg = 2.667;
};

// Calibrated multi-stage electrochemical cyclic capacity-aging law.
// Path-integral doses (x_sei, x_knee, x_cal) give:
//   SOH = exp(-sei_prefactor * x_sei^sei_exponent - (x_knee / knee_cycles)^knee_exponent
//             - calendar_prefactor * x_cal^calendar_exponent)
// Exact for Wang (2011) A123 LFP (15..60 C), Kollmeyer A123 v3 knee, Samsung 30T,
// Kokam Oxford, Panasonic NCR18650B, and Morrow 104Ah LFP calendar storage curves.
struct CyclicAgingLaw {
    bool enabled = false;
    double sei_prefactor = 0.;
    double sei_exponent = 0.55;
    double knee_cycles = 0.;
    double knee_exponent = 3.4;
    // Continuous time- and temperature-driven calendar aging (advances even at I = 0 rest/storage):
    //   dx_cal = (dt_s / 86400) * exp((Ea_cal / R) * (1/T_ref - 1/T))^(1 / z_cal)
    //   L_cal  = calendar_prefactor * x_cal^calendar_exponent
    // Zero preserves exact legacy cyclic-only profiles.
    double calendar_prefactor = 0.;
    double calendar_exponent = 0.75;
    double calendar_activation_j_per_mol = 30500.;
    double activation_energy_j_per_mol = 31500.;
    double reference_temperature_k = 298.15;
    double reference_c_rate = 0.5;
    double c_rate_exponent = 0.;
    double cold_plating_temp_k = 283.15;
    double cold_plating_rate_per_c = 0.;
    double cold_plating_activation_j_per_mol = 32000.;
    // Temperature-dependent high-C lithium plating onset (graphite Li+ diffusion limit):
    //   C_crit(T) = high_c_plating_onset_c_ref * exp((Ea_diff / R) * (1/T_ref - 1/T))
    // When > 0 and charging above C_crit(T), over-rate lithium plating activates even at 25 C
    // and vanishes at elevated T as solid-state diffusivity rises. Zero preserves exact legacy law.
    double high_c_plating_onset_c_ref = 0.;
    double high_c_plating_activation_j_per_mol = 36000.;
    double high_c_plating_rate = 0.;
    double high_c_plating_exponent = 1.5;
    double plating_knee_gain = 1.0;
    // Optional mechanism-level calibration parameters for decomposing cyclic aging into
    // SEI growth, cold lithium plating, high-T electrolyte dry-out, and mechanical LAM.
    // Defaults preserve exact calibrated total SOH while exposing physical channel shares.
    double lam_base_fraction = 0.20;
    double electrolyte_base_fraction = 0.08;
    double electrolyte_activation_j_per_mol = 58000.;
    double knee_electrolyte_fraction = 0.65;
    double plating_short_hazard_gain = 4.0;
    double electrolyte_r_growth_multiplier = 2.2;
};

struct ConversionLaw {
    bool enabled = false;
    double mass_kg = 0., reactant_cp = 1000., activated_cp = 1000., residue_cp = 1000.;
    double net_heat_j_per_kg = 0.;
    // Whole-cell electrical capacity at full charge; independent of R2 heat.
    // -1 is legacy compatibility (q_charge=q_R2 and SOC-dependent capacity).
    double full_charge_energy_j = -1.;
    double degradation_rate_per_s = .1, reaction_rate_per_s = .1;
    double reaction_reference_k = 500., reaction_activation_j_per_mol = 0.;
    double degradation_reference_k = 298.15, degradation_activation_j_per_mol = 40000.;
    // Effective access time: k1 = kArr / (1 + tau*kArr). Zero preserves Arrhenius.
    // This limits the fractional release rate, not the total reactive stock.
    double degradation_access_time_s = 0.;
    // Opt-in separation of stored charge from the chemical R2 reservoir.
    // D1 is cumulative degraded mass / original local reactant mass.
    bool internal_short_enabled = false;
    bool internal_short_shared_cell = false; // common electrical reserve, local parallel short paths
    double internal_short_onset = .3, internal_short_full = .5;
    bool internal_short_degradation_limited = false; // stochastic onset, R1-accessible charge only
    std::uint64_t internal_short_seed = 20261116ULL; // numerical ensemble seed, not a material fit
    double internal_short_time_s = 3.;               // full-conductance charge-energy decay time
    // Optional pre-accumulated internal-short hazard fraction (0 = fresh, (0,1) = stochastic clock seed,
    // >=1 = already-latched separator puncture e.g. dendrite/post-knee ISC from Aging).
    double initial_short_hazard_ratio = 0.;
    double initial_precursor_fraction = 0.;
    // Pre-existing protected charged Bc (not available to R2 until R1), distinct from aged Bd. Fractions
    // refer to the original reactive mass and their sum must not exceed one.
    double initial_charged_fraction = 0.;
    // Accumulated metallic lithium plating capacity-loss fraction [0..0.5] from cyclic aging.
    double initial_plating_fraction = 0.;
    // Thermal-stability onset temperature depression dT_onset >= 0 [K] applied to R1/R2 reference
    // temperatures (T_ref_eff = max(300 K, T_ref - dT_onset)). Zero preserves exact fresh kinetics.
    // Literature (Friesen 2016, Fleischhammer 2015, Ren 2019, Kwak 2026):
    //   non-plating SEI/cyclic aging: ~40 K/unit (~8-10 K at 20-25% SOH loss)
    //   metallic Li plating: ~350 K/unit (~35-52 K at 10-15% plating loss, capped at 65 K)
    double thermal_onset_shift_k = 0.;
    double aging_onset_shift_k_per_unit = 40.;
    double plating_onset_shift_k_per_unit = 350.;
    double max_onset_shift_k = 65.;
    // Charge-induced R1 hazard per nominal positive charge throughput. Zero disables it.
    // dH/dQ = -epsilon * H / Qnom; independent of thermal access time and runtime speed.
    double charge_degradation_per_nominal_charge = 0.;
    double charge_conversion_per_nominal_charge = 0.; // charging formation per nominal charge; NOT thermal R1
    // R1 byproduct split: φ of consumed A becomes B, 1-φ is inert residue.
    // φ=1 recovers A→B. This branch belongs to R1 aging, never to reversible charge storage.
    double precursor_yield = 1., precursor_yield_temperature_per_k = 0.;
    double precursor_temperature_ref_k = 298.15;
    // Reporting only; never a cutoff in the R2 kinetic law (fraction of m0/s).
    double runaway_reporting_rate_per_s = 1e-5;
    double gas_yield = 0., gas_chemical_fraction = 0.;
    // R2 gas yield: y0 exp(bT*(T-T0)) (rho/rho0)^brho.
    // An explicit volatile reservoir, when declared, is a separate mass source.
    // rho is condensed inventory per ORIGINAL local volume, not mesh density.
    double gas_yield_reference_k = 500., gas_yield_temperature_per_k = 0.;
    double gas_yield_density_exponent = 0., gas_yield_max = .95;
    double max_fraction_per_step = .01, max_temperature_step_k = .5;
    double residue_conductivity[3]{1., 1., 1.};
    int gas_compartment = -1;
    VolatileLaw volatile_phase;
    ResidueOxidationLaw residue_oxidation;
    CyclicAgingLaw cyclic_aging;
};

} // namespace battery
