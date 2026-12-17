#pragma once
#include "battery_native/chemistry/material_inventory.hpp"
#ifdef __CUDACC__
#define BN_HD __host__ __device__
#else
#define BN_HD
#endif
namespace battery {
// Dimensionless effective conductance, monotone in irreversible R1 damage.
BN_HD inline double internal_short_gate(const ConversionLaw& p, double damage) {
    return fmin(1., fmax(0., (damage-p.internal_short_onset) /
                             (p.internal_short_full-p.internal_short_onset)));
}
// Exact integral of the piecewise-linear gate for frozen-temperature R1:
// D(t)=D0+h*(1-exp(-r*t)). No extra damage state or iteration/substeps.
BN_HD inline double internal_short_exposure(const ConversionLaw& p, double d, double h,
                                           double r, double dt) {
    if (!internal_short_active(p) || !(dt>0.)) return 0.;
    if (internal_short_pre_latched(p))
        return dt/p.internal_short_time_s;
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
                                                    double horizon, double speed, double charge_aging_rate = 0.) {
    const double opened=s.healthy_charged_kg*(-expm1(-(degradation_rate(p,s.temperature_k)*speed+charge_aging_rate)*horizon));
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
    if (!internal_short_active(p)) return 0.;
    if (p.internal_short_shared_cell)
        return fmax(0.,s.released_energy_j-s.gross_reaction_energy_j);
    return fmax(0.,p.mass_kg*fraction*p.initial_charged_fraction*charge_energy_per_kg(p)+
                   s.electrical_chemical_input_j-s.precursor_charge_energy_j);
}
BN_HD inline double internal_short_power(const ConversionLaw& p, const ThermalState& s,
                                        double fraction, double speed) {
    if (!internal_short_active(p)) return 0.;
    if (internal_short_pre_latched(p))
        return speed*s.precursor_charge_energy_j/p.internal_short_time_s;
    if (p.internal_short_degradation_limited &&
        (!(s.internal_short_threshold>0.) || s.internal_short_hazard<s.internal_short_threshold)) return 0.;
    const double reserve=p.internal_short_degradation_limited?internal_short_accessible_energy(p,s):s.precursor_charge_energy_j;
    return speed*reserve/p.internal_short_time_s*
           internal_short_gate(p,s.degraded_mass_kg/(p.mass_kg*fraction));
}
} // namespace battery
#undef BN_HD
