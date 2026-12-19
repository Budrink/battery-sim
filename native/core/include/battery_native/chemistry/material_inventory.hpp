#pragma once
#include "battery_native/simulation/state.hpp"
#include <cmath>
#ifdef __CUDACC__
#define BN_HD __host__ __device__
#else
#define BN_HD
#endif
namespace battery {
BN_HD inline double charge_energy_per_kg(const ConversionLaw& p) {
    return p.full_charge_energy_j >= 0. ? p.full_charge_energy_j / p.mass_kg : p.net_heat_j_per_kg;
}
BN_HD inline double maximum_gas_yield(const ConversionLaw& p) {
    if (p.gas_yield == 0.)
        return 0.;
    if (p.gas_yield_temperature_per_k == 0. && p.gas_yield_density_exponent == 0.)
        return p.gas_yield;
    return p.gas_yield_max;
}
BN_HD inline double effective_gas_yield(const ConversionLaw& p, const ThermalState& s, double fraction) {
    // Ratio of bulk condensed densities in the same fixed control volume.
    const double ratio =
        fmax(1e-12, (s.reactant_kg + s.activated_kg + s.residue_kg) / (p.mass_kg * fraction));
    const double exponent = p.gas_yield_temperature_per_k * (s.temperature_k - p.gas_yield_reference_k) +
                            p.gas_yield_density_exponent * log(ratio);
    return fmin(p.gas_yield_max, p.gas_yield * exp(fmin(80., fmax(-80., exponent))));
}
BN_HD inline double arrhenius_rate(double rate, double activation, double reference, double temperature) {
    return rate *
           exp(fmin(80., fmax(-80., activation / 8.31446261815324 * (1 / reference - 1 / temperature))));
}
BN_HD inline double conversion_capacity(const ConversionLaw& p, const ThermalState& s, double cref,
                                        double fraction) {
    // Electrical classification must not change material heat capacity.
    // Legacy contracts retain their original A/Bc convention until migrated.
    const double protected_mass = p.full_charge_energy_j >= 0. ? s.healthy_charged_kg : 0.;
    return cref - p.mass_kg * fraction * p.reactant_cp + (s.reactant_kg + protected_mass) * p.reactant_cp +
           (s.activated_kg - protected_mass) * p.activated_cp + s.residue_kg * p.residue_cp -
           (p.volatile_phase.initial_mass_kg * fraction - s.liquid_kg) * p.volatile_phase.liquid_cp;
}
BN_HD inline double conversion_min_capacity(const ConversionLaw& p, double cref, double fraction) {
    return cref - p.mass_kg * fraction * p.reactant_cp -
           p.volatile_phase.initial_mass_kg * fraction * p.volatile_phase.liquid_cp +
           p.mass_kg * fraction *
               fmin(p.reactant_cp, fmin(p.activated_cp, (1 - maximum_gas_yield(p)) * p.residue_cp));
}
BN_HD inline double compute_thermal_onset_shift_k(const ConversionLaw& p, double aging_fraction,
                                                  double plating_fraction) {
    const double f_age = fmax(0., fmin(1., aging_fraction));
    const double f_plt = fmax(0., fmin(f_age > 0. ? f_age : 1., plating_fraction));
    const double f_other = fmax(0., f_age - f_plt);
    const double raw = fmax(0., p.aging_onset_shift_k_per_unit) * f_other +
                       fmax(0., p.plating_onset_shift_k_per_unit) * f_plt;
    return p.max_onset_shift_k > 0. ? fmin(p.max_onset_shift_k, raw) : raw;
}
BN_HD inline double effective_onset_shift_k(const ConversionLaw& p) {
    const double raw = fmax(0., p.thermal_onset_shift_k);
    return p.max_onset_shift_k > 0. ? fmin(p.max_onset_shift_k, raw) : raw;
}
BN_HD inline double shifted_reference_k(double t_ref, double shift_k) {
    return shift_k > 0. ? fmax(300., t_ref - shift_k) : t_ref;
}
BN_HD inline double degradation_rate(const ConversionLaw& p, double t) {
    const double shift = effective_onset_shift_k(p);
    const double t_ref = shifted_reference_k(p.degradation_reference_k, shift);
    const double rate = arrhenius_rate(p.degradation_rate_per_s, p.degradation_activation_j_per_mol, t_ref, t);
    const double tau = p.degradation_access_time_s;
    if (tau == 0. || rate == 0.)
        return rate;
    // Equivalent harmonic form avoids overflow at large tau*rate. No extra
    // exponentials, device synchronization or time-step dependent clipping.
    return tau * rate <= 1. ? rate / (1. + tau * rate) : 1. / (tau + 1. / rate);
}
BN_HD inline double completion_rate(const ConversionLaw& p, double t) {
    const double shift = effective_onset_shift_k(p);
    const double t_ref = shifted_reference_k(p.reaction_reference_k, shift);
    return arrhenius_rate(p.reaction_rate_per_s, p.reaction_activation_j_per_mol, t_ref, t);
}
BN_HD inline double conversion_chemical(const ConversionLaw& p, const ThermalState& s) {
    const double residue_ox =
        p.residue_oxidation.rate_per_s > 0.
            ? p.residue_oxidation.heat_j_per_kg * (s.reactant_kg + s.activated_kg + s.residue_kg)
            : 0.;
    return p.net_heat_j_per_kg * (s.reactant_kg + s.activated_kg) + s.precursor_charge_energy_j +
           s.liquid_kg * p.volatile_phase.chemical_j_per_kg + residue_ox;
}
BN_HD inline double healthy_mass(const ThermalState& s) {
    return s.reactant_kg + s.healthy_charged_kg;
}
// activated_kg is the combined inventory retained by the state format:
// protected charged material + R1-released precursor. Only the latter burns.
BN_HD inline double available_precursor_mass(const ThermalState& s) {
    return fmax(0., s.activated_kg - s.healthy_charged_kg);
}
BN_HD inline bool internal_short_pre_latched(const ConversionLaw& p) {
    return p.initial_short_hazard_ratio >= 1.;
}
BN_HD inline bool internal_short_active(const ConversionLaw& p) {
    return p.internal_short_enabled || internal_short_pre_latched(p);
}
BN_HD inline double available_charge_energy(const ConversionLaw& p, const ThermalState& s) {
    // This helper is the reserve accessible to R2, NOT the independent ISC reserve.
    // With no R1 precursor there is no R2-accessible electrical energy.
    // Guard before subtracting paid reserves: FMA roundoff in q*Bc must not
    // become apparent power when multiplied by a very fast R2 rate.
    if (internal_short_active(p) || !(available_precursor_mass(s)>0.)) return 0.;
    return fmax(0., s.precursor_charge_energy_j - charge_energy_per_kg(p) * s.healthy_charged_kg);
}
BN_HD inline double charge_capacity_fraction(const ConversionLaw& p, const ThermalState& s, double fraction) {
    return fmin(1., fmax(0., healthy_mass(s) / (p.mass_kg * fraction)));
}
// Frozen-on-substep R1 byproduct fraction, shared by thermal and charge-induced aging.
// Reversible charge storage never uses this branch.
BN_HD inline double precursor_branch(const ConversionLaw& p, double temperature) {
    if (p.precursor_yield >= 1. && p.precursor_yield_temperature_per_k == 0.)
        return 1.;
    const double exponent =
        p.precursor_yield_temperature_per_k * (temperature - p.precursor_temperature_ref_k);
    return fmin(1., fmax(0., p.precursor_yield * exp(fmin(80., fmax(-80., exponent)))));
}
BN_HD inline void refresh_conversion(const ConversionLaw& p, ThermalState& s, double fraction, double speed) {
    const double m0 = p.mass_kg * fraction;
    s.damage = fmin(1., fmax(0., s.degraded_mass_kg / m0));
    s.chemical_energy_remaining_j = conversion_chemical(p, s);
    const double power = completion_rate(p, s.temperature_k) *
                         (available_precursor_mass(s) * p.net_heat_j_per_kg + available_charge_energy(p, s)) *
                         (1 - p.gas_chemical_fraction) * speed;
    s.chemical_power_w = power;
    const double progress = fmin(1., fmax(0., 1 - (s.reactant_kg + s.activated_kg) / m0));
    for (int k = 0; k < 3; ++k)
        s.conductivity_factor[k] = exp(progress * log(p.residue_conductivity[k]));
    if (s.runaway_started_s >= 0) {
        if (s.reactant_kg + s.activated_kg <= m0 * 1e-12)
            s.mode = CellMode::Spent;
        else {
            const double rate = completion_rate(p, s.temperature_k) * available_precursor_mass(s) * speed;
            s.mode = rate > m0 * p.runaway_reporting_rate_per_s ? CellMode::Runaway : CellMode::Quenched;
        }
    }
}
// Stable convolution of two decays, including coincident/zero rates.
BN_HD inline double decay_feed(double a, double b, double dt) {
    const double difference = fabs(a - b);
    return exp(-fmin(a, b) * dt) * (difference > 0 ? -expm1(-difference * dt) / difference : dt);
}
// All charge-induced B costs electrical work, even if it reacts in this step.
// Electrical storage price is independent of intrinsic chemistry in migrated
// models. Legacy files retain q_charge=q_intrinsic. Pre-existing q*A is not payment.
BN_HD inline double charging_rate_within_budget(const ConversionLaw& p, double unconstrained,
                                                double reactant_kg, double dt, double speed, double room_j) {
    if (!(unconstrained > 0.))
        return 0.;
    const double price = charge_energy_per_kg(p);
    if (!(price > 0.) || !(reactant_kg > 0.))
        return unconstrained;
    if (!(room_j > 0.) || !(dt > 0.) || !(speed > 0.))
        return 0.;
    return fmin(unconstrained, room_j / (price * reactant_kg * dt * speed));
}
struct MaterialTransfers {
    double degraded_kg, charged_kg, reacted_kg, charge_work_j, sterilized_j, released_j;
};
// Exact frozen-T triangular system, not split instantaneous reactions:
// A --charge--> Bc; A,Bc --R1--> phi*Bd+(1-phi)*S;
// Bd --R2--> condensed products + gas. Bc stays protected until R1 acts.
// All rates have units 1/s. Equal rates require no singular divisions.
BN_HD inline MaterialTransfers advance_material_inventory(const ConversionLaw& p, ThermalState& s, double dt,
                                                          double speed, double charge_rate, double phi,
                                                          double charge_aging_rate = 0.) {
    const double r = degradation_rate(p, s.temperature_k) * speed + charge_aging_rate;
    const double c = charge_rate * speed;
    const double b = completion_rate(p, s.temperature_k) * speed, a = r + c;
    const double before_a = s.reactant_kg, before_b = s.activated_kg, before_c = s.healthy_charged_kg;
    const double decay = exp(-b * dt), da = before_a * (-expm1(-a * dt));
    const double charged = a > 0 ? da * c / a : 0.;
    // H=A+Bc obeys H'=-r*H; charge only redistributes the healthy stock.
    const double healthy = before_a + before_c;
    const double new_c = exp(-r * dt) * (before_c + before_a * (-expm1(-c * dt)));
    const double r1_c = r > 0 ? fmax(0., before_c + charged - new_c) : 0.;
    const double degraded = healthy * (-expm1(-r * dt)), inert = (1 - phi) * degraded;
    const double new_bd =
        available_precursor_mass(s) * decay + phi * r * healthy * decay_feed(r, b, dt);
    const double new_b = new_c + new_bd;
    const double reacted = b > 0 ? fmax(0., before_b - before_c + phi * degraded - new_bd) : 0.;
    const double price = charge_energy_per_kg(p), charge_work = price * charged;
    // Every healthy Bc owns exactly q of paid charge energy per kg. R1 may
    // retain it in Bd or make it inaccessible in S, but never release it as heat.
    const double sterile_extra = internal_short_active(p) ? 0. : price * (1 - phi) * r1_c;
    // Accessible electrical reserve E obeys E'=phi*q*r*Bc-b*E.
    // Integrate together with R1/R2, so feed can burn within this same step.
    const double before_accessible = available_charge_energy(p, s);
    const double charge_feed = before_c * decay_feed(r, b, dt) +
                               before_a * fmax(0., decay_feed(r, b, dt) - decay_feed(a, b, dt));
    const double new_accessible = before_accessible * decay + price * phi * r * charge_feed;
    const double new_extra = internal_short_active(p) ? s.precursor_charge_energy_j + charge_work
                                  : b > 0 ? price * new_c + new_accessible
                                  : fmax(0., s.precursor_charge_energy_j + charge_work - sterile_extra);
    const double extra_released = !internal_short_active(p) && b > 0
        ? fmax(0., before_accessible + price * phi * r1_c - new_accessible) : 0.;
    const double sterile = p.net_heat_j_per_kg * inert + sterile_extra;
    const double released = p.net_heat_j_per_kg * reacted + extra_released;
    s.reactant_kg = before_a - da;
    s.healthy_charged_kg = new_c;
    s.activated_kg = new_b;
    s.degraded_mass_kg += degraded;
    s.precursor_charge_energy_j = new_extra;
    s.precursor_from_charge_kg += charged;
    s.precursor_from_degradation_kg += phi * degraded;
    s.electrical_chemical_input_j += charge_work;
    s.sterilized_chemical_j += sterile;
    s.residue_kg += inert;
    return {degraded, charged, reacted, charge_work, sterile, released};
}
} // namespace battery
#undef BN_HD
