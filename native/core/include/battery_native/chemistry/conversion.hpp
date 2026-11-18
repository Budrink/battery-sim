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
BN_HD inline double degradation_rate(const ConversionLaw& p, double t) {
    const double rate = arrhenius_rate(p.degradation_rate_per_s, p.degradation_activation_j_per_mol,
                                       p.degradation_reference_k, t);
    const double tau = p.degradation_access_time_s;
    if (tau == 0. || rate == 0.)
        return rate;
    // Equivalent harmonic form avoids overflow at large tau*rate. No extra
    // exponentials, device synchronization or time-step dependent clipping.
    return tau * rate <= 1. ? rate / (1. + tau * rate) : 1. / (tau + 1. / rate);
}
BN_HD inline double completion_rate(const ConversionLaw& p, double t) {
    return arrhenius_rate(p.reaction_rate_per_s, p.reaction_activation_j_per_mol, p.reaction_reference_k, t);
}
BN_HD inline double conversion_chemical(const ConversionLaw& p, const ThermalState& s) {
    return p.net_heat_j_per_kg * (s.reactant_kg + s.activated_kg) + s.precursor_charge_energy_j +
           s.liquid_kg * p.volatile_phase.chemical_j_per_kg;
}
BN_HD inline double healthy_mass(const ThermalState& s) {
    return s.reactant_kg + s.healthy_charged_kg;
}
// activated_kg is the combined inventory retained by the state format:
// protected charged material + R1-released precursor. Only the latter burns.
BN_HD inline double available_precursor_mass(const ThermalState& s) {
    return fmax(0., s.activated_kg - s.healthy_charged_kg);
}
BN_HD inline double available_charge_energy(const ConversionLaw& p, const ThermalState& s) {
    // This helper is the reserve accessible to R2, NOT the independent ISC reserve.
    // With no R1 precursor there is no R2-accessible electrical energy.
    // Guard before subtracting paid reserves: FMA roundoff in q*Bc must not
    // become apparent power when multiplied by a very fast R2 rate.
    if (p.internal_short_enabled || !(available_precursor_mass(s)>0.)) return 0.;
    return fmax(0., s.precursor_charge_energy_j - charge_energy_per_kg(p) * s.healthy_charged_kg);
}
BN_HD inline double charge_capacity_fraction(const ConversionLaw& p, const ThermalState& s, double fraction) {
    return fmin(1., fmax(0., healthy_mass(s) / (p.mass_kg * fraction)));
}
// Frozen-on-substep R1 byproduct fraction. Charging never uses this branch.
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
                                                          double speed, double charge_rate, double phi) {
    const double r = degradation_rate(p, s.temperature_k) * speed, c = charge_rate * speed;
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
    const double sterile_extra = p.internal_short_enabled ? 0. : price * (1 - phi) * r1_c;
    // Accessible electrical reserve E obeys E'=phi*q*r*Bc-b*E.
    // Integrate together with R1/R2, so feed can burn within this same step.
    const double before_accessible = available_charge_energy(p, s);
    const double charge_feed = before_c * decay_feed(r, b, dt) +
                               before_a * fmax(0., decay_feed(r, b, dt) - decay_feed(a, b, dt));
    const double new_accessible = before_accessible * decay + price * phi * r * charge_feed;
    const double new_extra = p.internal_short_enabled ? s.precursor_charge_energy_j + charge_work
                                  : b > 0 ? price * new_c + new_accessible
                                  : fmax(0., s.precursor_charge_energy_j + charge_work - sterile_extra);
    const double extra_released = !p.internal_short_enabled && b > 0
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
// Dimensionless effective conductance, monotone in irreversible R1 damage.
BN_HD inline double internal_short_gate(const ConversionLaw& p, double damage) {
    return fmin(1., fmax(0., (damage-p.internal_short_onset) /
                             (p.internal_short_full-p.internal_short_onset)));
}
// Exact integral of the piecewise-linear gate for frozen-temperature R1:
// D(t)=D0+h*(1-exp(-r*t)). No extra damage state or iteration/substeps.
BN_HD inline double internal_short_exposure(const ConversionLaw& p, double d, double h,
                                           double r, double dt) {
    if (!p.internal_short_enabled || !(dt>0.)) return 0.;
    if (!(r>0.) || !(h>0.) || d>=p.internal_short_full)
        return dt*internal_short_gate(p,d)/p.internal_short_time_s;
    const double end=d+h*(-expm1(-r*dt));
    if (end<=p.internal_short_onset) return 0.;
    const double begin=d>=p.internal_short_onset ? 0.
        : -log1p(-(p.internal_short_onset-d)/h)/r;
    const double finish=end<=p.internal_short_full ? dt
        : -log1p(-(p.internal_short_full-d)/h)/r;
    const double span=fmax(0.,finish-begin), x=r*span;
    // span-(1-exp(-r*span))/r without cancellation for a short interval.
    const double remainder=x<1e-4 ? span*x*(.5-x/6.+x*x/24.)
                                 : span+expm1(-x)/r;
    const double at_begin=d+h*(-expm1(-r*begin));
    const double ramp=((at_begin-p.internal_short_onset)*span+
                        h*exp(-r*begin)*remainder)/(p.internal_short_full-p.internal_short_onset);
    return fmax(0.,ramp+dt-finish)/p.internal_short_time_s;
}
BN_HD inline double discharge_internal_short(ThermalState& s, double exposure) {
    if (!(exposure>0.) || !(s.precursor_charge_energy_j>0.)) return 0.;
    const double fraction=-expm1(-exposure);
    const double heat=s.precursor_charge_energy_j*fraction;
    s.precursor_charge_energy_j-=heat;
    // Discharged healthy material returns to uncharged A, not to R2 precursor.
    // This permits paid recharging without creating or destroying reactive mass.
    const double uncharged=s.healthy_charged_kg*fraction;
    s.healthy_charged_kg-=uncharged;
    s.activated_kg-=uncharged;
    s.reactant_kg+=uncharged;
    return heat;
}
// R1 unlocks paid electrical stock; R2 has its own independent chemical stock.
BN_HD inline double internal_short_accessible_energy(const ConversionLaw& p, const ThermalState& s) {
    return fmax(0., s.precursor_charge_energy_j-charge_energy_per_kg(p)*s.healthy_charged_kg);
}
// Upper bound over the source operator's frozen-temperature R1 interval.
// Newly paid charging is bounded separately by the existing common-work bound.
BN_HD inline double internal_short_accessible_bound(const ConversionLaw& p, const ThermalState& s,
                                                    double horizon, double speed) {
    const double opened=s.healthy_charged_kg*(-expm1(-degradation_rate(p,s.temperature_k)*speed*horizon));
    return internal_short_accessible_energy(p,s)+charge_energy_per_kg(p)*opened;
}
BN_HD inline double discharge_accessible_short(const ConversionLaw& p, ThermalState& s, double exposure) {
    const double heat=internal_short_accessible_energy(p,s)*(-expm1(-fmax(0.,exposure)));
    s.precursor_charge_energy_j-=heat; // protected material and chemical mass are untouched
    return heat;
}
// SplitMix64: one Exp(1) draw per stable cell ID and seed, never per node/step.
BN_HD inline double internal_short_threshold(std::uint64_t key) {
    key+=0x9e3779b97f4a7c15ULL;
    key=(key^(key>>30))*0xbf58476d1ce4e5b9ULL;
    key=(key^(key>>27))*0x94d049bb133111ebULL;
    key^=key>>31;
    const double u=(double(key>>12)+.5)*0x1p-52; // strictly inside (0,1)
    return -log(u);
}
inline std::uint64_t internal_short_cell_key(const std::string& id, std::uint64_t seed) {
    std::uint64_t hash=14695981039346656037ULL;
    for(unsigned char c:id){hash^=c;hash*=1099511628211ULL;}
    return hash^seed;
}
BN_HD inline double internal_short_hazard_rate(const ConversionLaw& p, const ThermalState& s,
                                               double fraction, double speed) {
    if (!(p.full_charge_energy_j>0.)) return 0.;
    // E_access/E_full is the accessible charged equivalent mass / original mass.
    return speed*internal_short_accessible_energy(p,s)/p.full_charge_energy_j*
        internal_short_gate(p,s.degraded_mass_kg/(p.mass_kg*fraction))/p.internal_short_time_s;
}
// Constant-rate interval: exact crossing time, then only post-breakdown heating.
BN_HD inline double advance_short_hazard(double& hazard, double threshold, double rate, double dt) {
    if (!(threshold>0.) || !(dt>0.)) return 0.;
    if (hazard>=threshold) return dt;
    if (!(rate>0.)) return 0.;
    const double wait=(threshold-hazard)/rate;
    hazard=fmin(threshold,hazard+rate*dt);
    return fmax(0.,dt-wait);
}
BN_HD inline double internal_short_released(const ConversionLaw& p, const ThermalState& s,
                                           double fraction) {
    if (!p.internal_short_enabled) return 0.;
    if (p.internal_short_shared_cell)
        return fmax(0.,s.released_energy_j-s.gross_reaction_energy_j);
    return fmax(0.,p.mass_kg*fraction*p.initial_charged_fraction*charge_energy_per_kg(p)+
                   s.electrical_chemical_input_j-s.precursor_charge_energy_j);
}
BN_HD inline double internal_short_power(const ConversionLaw& p, const ThermalState& s,
                                        double fraction, double speed) {
    if (!p.internal_short_enabled) return 0.;
    if (p.internal_short_degradation_limited &&
        (!(s.internal_short_threshold>0.) || s.internal_short_hazard<s.internal_short_threshold)) return 0.;
    const double reserve=p.internal_short_degradation_limited?internal_short_accessible_energy(p,s):s.precursor_charge_energy_j;
    return speed*reserve/p.internal_short_time_s*
           internal_short_gate(p,s.degraded_mass_kg/(p.mass_kg*fraction));
}
// R2 energy/gas closure. Transfer geometries are deliberately outside this law.
BN_HD inline double advance_conversion(const ConversionLaw& p, const GasModel& g, ThermalState& s,
                                       double fraction, double dt, double speed, double time,
                                       double charge_rate = 0.) {
    s.generated_gas_kg = s.generated_gas_energy_j = s.generated_gas_chemical_j = 0.;
    const double kb = completion_rate(p, s.temperature_k) * speed;
    const double phi = precursor_branch(p, s.temperature_k);
    const double yield = effective_gas_yield(p, s, fraction);
    const bool reporting_onset = kb * available_precursor_mass(s) > p.mass_kg * fraction * p.runaway_reporting_rate_per_s;
    if (reporting_onset && s.runaway_started_s < 0)
        s.runaway_started_s = time;
    double short_heat=0., exposure=0., half_exposure=0.;
    if (p.internal_short_enabled && !p.internal_short_shared_cell) {
        const double m0=p.mass_kg*fraction, d=s.degraded_mass_kg/m0, h=healthy_mass(s)/m0;
        const double r=degradation_rate(p,s.temperature_k)*speed;
        // Split discharge around charging/material conversion. Without external
        // charging the electrical decay is exact for frozen temperature.
        exposure=internal_short_exposure(p,d,h,r,dt)*speed;
        half_exposure=internal_short_exposure(p,d,h,r,.5*dt)*speed;
        short_heat=discharge_internal_short(s,half_exposure);
    }
    const auto flow = advance_material_inventory(p, s, dt, speed, charge_rate, phi);
    short_heat+=discharge_internal_short(s,fmax(0.,exposure-half_exposure));
    s.residue_kg += (1 - yield) * flow.reacted_kg;
    const double released = flow.released_j;
    const double fuel = p.gas_chemical_fraction * released;
    const double generated = released - fuel;
    s.gross_reaction_energy_j += generated;
    // The existing reserve/thermal ledger includes ISC, but gas fuel and R2
    // diagnostics do not. This is stored energy release, NOT external I*U work.
    s.released_energy_j += generated+short_heat;
    s.generated_gas_kg = yield * flow.reacted_kg;
    s.r2_generated_gas_kg += s.generated_gas_kg;
    s.r2_reacted_kg += flow.reacted_kg;
    s.generated_gas_energy_j =
        s.generated_gas_kg * g.cv_j_per_kg_k * (s.temperature_k - g.reference_temperature_k);
    s.generated_gas_chemical_j = fuel;
    return generated+short_heat - s.generated_gas_energy_j;
}
} // namespace battery
#undef BN_HD
