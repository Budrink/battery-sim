#pragma once
#include "battery_native/chemistry/internal_short.hpp"
#ifdef __CUDACC__
#define BN_HD __host__ __device__
#else
#define BN_HD
#endif
namespace battery {
// R2 energy/gas closure. Transfer geometries are deliberately outside this law.
BN_HD inline double advance_conversion(const ConversionLaw& p, const GasModel& g, ThermalState& s,
                                       double fraction, double dt, double speed, double time,
                                       double charge_rate = 0., double charge_aging_rate = 0.,
                                       bool enable_short = true) {
    s.generated_gas_kg = s.generated_gas_energy_j = s.generated_gas_chemical_j = 0.;
    const double kb = completion_rate(p, s.temperature_k) * speed;
    const double phi = precursor_branch(p, s.temperature_k);
    const double yield = effective_gas_yield(p, s, fraction);
    const bool reporting_onset = kb * available_precursor_mass(s) > p.mass_kg * fraction * p.runaway_reporting_rate_per_s;
    if (reporting_onset && s.runaway_started_s < 0)
        s.runaway_started_s = time;
    double short_heat=0., exposure=0., half_exposure=0.;
    if (internal_short_active(p) && !p.internal_short_shared_cell && enable_short) {
        const double m0=p.mass_kg*fraction, d=s.degraded_mass_kg/m0, h=healthy_mass(s)/m0;
        const double r=degradation_rate(p,s.temperature_k)*speed+charge_aging_rate;
        // Split discharge around charging/material conversion. Without external
        // charging the electrical decay is exact for frozen temperature.
        exposure=internal_short_exposure(p,d,h,r,dt)*speed;
        half_exposure=internal_short_exposure(p,d,h,r,.5*dt)*speed;
        short_heat=discharge_internal_short(s,half_exposure);
    }
    const auto flow = advance_material_inventory(p, s, dt, speed, charge_rate, phi, charge_aging_rate);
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
    if (p.residue_oxidation.rate_per_s > 0.)
        s.sterilized_chemical_j += s.generated_gas_kg * p.residue_oxidation.heat_j_per_kg;
    s.r2_generated_gas_kg += s.generated_gas_kg;
    s.r2_reacted_kg += flow.reacted_kg;
    s.generated_gas_energy_j =
        s.generated_gas_kg * g.cv_j_per_kg_k * (s.temperature_k - g.reference_temperature_k);
    s.generated_gas_chemical_j = fuel;
    return generated+short_heat - s.generated_gas_energy_j;
}
} // namespace battery
#undef BN_HD
