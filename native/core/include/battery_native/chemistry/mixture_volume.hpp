#pragma once
#include "battery_native/gas/transport/mass_mesh.hpp"
#include "battery_native/simulation/state.hpp"

#ifdef __CUDACC__
#define VOLUME_HD __host__ __device__
#else
#define VOLUME_HD
#endif
namespace battery {
// R1 inert material and R2 condensed products share a storage field, but not
// an occupied-volume law. R1 changes chemical availability, not specific
// volume in this reduced model. The configured residue density describes R2
// products only. Existing cumulative R2 ledgers recover their retained mass,
// including temperature-dependent yields; no new inventory or fitted rate.
VOLUME_HD inline double r2_condensed_mass(const ThermalState& s) {
    return s.r2_reacted_kg - s.r2_generated_gas_kg;
}
VOLUME_HD inline double mixture_free_volume(const MassBinding& b, const ThermalState& s,
                                           double initial_pore_m3) {
    double volume = initial_pore_m3;
    if (b.reactant_density > 0.) {
        const double products = r2_condensed_mass(s);
        const double original_density_mass = s.reactant_kg + s.activated_kg + s.residue_kg - products;
        volume += (b.initial_reactant_kg - original_density_mass) / b.reactant_density
                  - products / b.residue_density;
    }
    if (b.initial_liquid_kg > 0.)
        volume += (b.initial_liquid_kg - s.liquid_kg) / b.liquid_density;
    // No volume floor: incompatible real expansion must still fail validation.
    return volume;
}
} // namespace battery
#undef VOLUME_HD
