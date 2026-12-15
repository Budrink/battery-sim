#pragma once
#include "battery_native/chemistry/conversion.hpp"
#ifdef __CUDACC__
#define RO_HD __host__ __device__
#else
#define RO_HD
#endif
namespace battery {
// Slow O2-limited post-runaway oxidation (smoldering) of solid residue in air.
// Identically zero when rate_per_s == 0, residue_kg == 0, or oxidizer_kg == 0
// (e.g. sealed or inert N2 single-cell tests). Conserves mass, O2, chemical
// energy and thermal energy exactly in the local LTE solid+gas mixture.
RO_HD inline double advance_residue_oxidation(const ConversionLaw& c, ThermalState& s, GasState& g,
                                              double cref, double fraction, const GasModel& model,
                                              double duration) {
    const auto& r = c.residue_oxidation;
    if (!(r.rate_per_s > 0. && r.heat_j_per_kg > 0. && r.o2_per_kg > 0. && duration > 0.))
        return 0.;
    if (!(s.residue_kg > 0. && g.oxidizer_kg > 0.))
        return 0.;
    const double tref = model.reference_temperature_k, cv = model.cv_j_per_kg_k;
    const double cs = conversion_capacity(c, s, cref, fraction);
    const double cap0 = cs + cv * g.mass_kg;
    const double sensible = s.stored_energy_j + g.energy_j - cref * tref;
    const double t0 = tref + sensible / cap0;
    const double k = arrhenius_rate(r.rate_per_s, r.activation_j_per_mol, r.reference_k, t0);
    const double max_res = fmin(s.residue_kg, g.oxidizer_kg / r.o2_per_kg);
    if (!(max_res > 0. && k > 0.))
        return 0.;
    const double dm_res = max_res * (-expm1(-k * duration));
    const double dm_o2 = dm_res * r.o2_per_kg;
    const double q = dm_res * r.heat_j_per_kg;
    const double cap1 = cap0 + dm_res * (cv - c.residue_cp);
    const double t1 = tref + (sensible + q) / cap1;
    s.residue_kg = fmax(0., s.residue_kg - dm_res);
    s.released_energy_j += q;
    s.chemical_energy_remaining_j = conversion_chemical(c, s);
    g.mass_kg += dm_res;
    g.oxidizer_kg = fmax(0., g.oxidizer_kg - dm_o2);
    g.consumed_oxidizer_kg += dm_o2;
    s.temperature_k = g.temperature_k = t1;
    s.stored_energy_j = cref * tref + (cs - dm_res * c.residue_cp) * (t1 - tref);
    g.energy_j = g.mass_kg * cv * (t1 - tref);
    g.pressure_pa = g.mass_kg * model.specific_r_j_per_kg_k * t1 / g.free_volume_m3;
    return q;
}
} // namespace battery
#undef RO_HD
