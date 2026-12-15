#pragma once
#include "battery_native/electrical/charge_aging.hpp"
#include "battery_native/model/aging_spec.hpp"
#include "battery_native/model/chemistry_spec.hpp"
#include "battery_native/model/electrical_spec.hpp"
#include <cmath>
#ifdef __CUDACC__
#define EXT_AGING_HD __host__ __device__
#else
#define EXT_AGING_HD
#endif

namespace battery {

// Layer 2 (Pure Physics Laws & Constitutive Closures):
// Stateless, header-only formulas for bolted-joint terminal/busbar oxidation,
// dielectric immersion fluid thermo-oxidative aging, and aged cell conductivity
// including electrolyte dry-out resistance acceleration.

EXT_AGING_HD inline double effective_aged_conductivity_ratio(const ElectricalLaw& elec, const ConversionLaw& conv,
                                                             double d1, const DegradationBreakdown& breakdown) {
    const double prod_cond = fmax(0.05, fmin(0.95, elec.product_conductivity_ratio));
    const double elec_extra =
        conv.cyclic_aging.enabled
            ? fmax(0.0, conv.cyclic_aging.electrolyte_r_growth_multiplier - 1.0) * fmax(0.0, breakdown.electrolyte)
            : 0.0;
    const double d_deg = fmax(0.0, fmin(0.90, d1 + 0.5 * elec_extra));
    return fmax(prod_cond, (1.0 - d_deg) + d_deg * prod_cond);
}

EXT_AGING_HD inline double advance_busbar_oxidation(const BusbarOxidationLaw& law, double r_ox_ohm, double temp_k,
                                                    double i_rms_a, double q_nom_c, double cycle_duration_s,
                                                    double fault_extra_temp_k = 0.0) {
    if (!law.enabled || !(cycle_duration_s > 0.0) || !(law.rate_ohm_per_ref_cycle > 0.0))
        return fmax(0.0, r_ox_ohm);
    constexpr double kGasR = 8.314462618;
    const double t_term_k = fmax(240.0, fmin(500.0, temp_k + fmax(0.0, fault_extra_temp_k)));
    const double t_ref_k = fmax(220.0, law.reference_temperature_k);
    const double arg = fmax(-3.0, fmin(5.0, (law.activation_energy_j_per_mol / kGasR) * (1.0 / t_ref_k - 1.0 / t_term_k)));
    const double arr_ox = exp(arg);
    const double i_ref = fmax(10.0, (q_nom_c / 3600.0) * fmax(0.05, law.reference_c_rate));
    const double curr_fac = 1.0 + fmax(0.0, law.current_acceleration_gain) * pow(fmax(0.0, i_rms_a) / i_ref, 2.0);
    const double ref_s = fmax(1.0, law.reference_cycle_duration_s);
    const double dr_ox = law.rate_ohm_per_ref_cycle * (cycle_duration_s / ref_s) * arr_ox * curr_fac;
    return fmin(fmax(0.0, law.max_resistance_ohm), fmax(0.0, r_ox_ohm) + dr_ox);
}

EXT_AGING_HD inline double advance_dielectric_aging(const DielectricAgingLaw& law, double aging_fraction,
                                                    double fluid_temp_k, double cycle_duration_s) {
    const double clamped = fmax(0.0, fmin(1.0, aging_fraction));
    if (!law.enabled || !(cycle_duration_s > 0.0) || !(law.rate_per_ref_cycle > 0.0))
        return clamped;
    constexpr double kGasR = 8.314462618;
    const double t_eff_k = fmax(240.0, fmin(550.0, fluid_temp_k));
    const double t_ref_k = fmax(220.0, law.reference_temperature_k);
    const double arg = fmax(-3.0, fmin(6.0, (law.activation_energy_j_per_mol / kGasR) * (1.0 / t_ref_k - 1.0 / t_eff_k)));
    const double ref_s = fmax(1.0, law.reference_cycle_duration_s);
    const double d_fl = law.rate_per_ref_cycle * (cycle_duration_s / ref_s) * exp(arg);
    return fmin(1.0, clamped + (1.0 - clamped) * fmax(0.0, d_fl));
}

EXT_AGING_HD inline double dielectric_viscosity_multiplier(const DielectricAgingLaw& law, double aging_fraction,
                                                           bool is_liquid) {
    if (!is_liquid) return 1.0;
    return 1.0 + fmax(0.0, law.viscosity_growth_gain) * fmax(0.0, fmin(1.0, aging_fraction));
}

EXT_AGING_HD inline double dielectric_breakdown_kv(const DielectricAgingLaw& law, double fresh_bdv_kv,
                                                   double aging_fraction) {
    const double loss = fmax(0.0, fmin(0.95, law.bdv_loss_gain * fmax(0.0, fmin(1.0, aging_fraction))));
    return fmax(0.0, fresh_bdv_kv) * (1.0 - loss);
}

} // namespace battery
#undef EXT_AGING_HD
