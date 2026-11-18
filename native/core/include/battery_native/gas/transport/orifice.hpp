#pragma once
#include "battery_native/simulation/state.hpp"
#include <cmath>
#ifdef __CUDACC__
#define ORIFICE_HD __host__ __device__
#else
#define ORIFICE_HD
#endif
namespace battery {
// Compressible aperture flow and advected specific enthalpy; no chemistry.
ORIFICE_HD inline double gas_orifice_flow(double pup, double pdown, double temperature, double area, double cd,
                                     const GasModel& g) {
    if (pup <= pdown || pup <= 0 || area <= 0)
        return 0.;
    const double gamma = 1 + g.specific_r_j_per_kg_k / g.cv_j_per_kg_k;
    const double ratio = fmax(0., pdown / pup), critical = pow(2 / (gamma + 1), gamma / (gamma - 1));
    const double f = ratio <= critical
                         ? sqrt(gamma) * pow(2 / (gamma + 1), (gamma + 1) / (2 * (gamma - 1)))
                         : sqrt(fmax(0., 2 * gamma / (gamma - 1) *
                                             (pow(ratio, 2 / gamma) - pow(ratio, (gamma + 1) / gamma))));
    return cd * area * pup / sqrt(g.specific_r_j_per_kg_k * temperature) * f;
}
ORIFICE_HD inline double gas_enthalpy(const GasState& s, const GasModel& g) {
    return g.cv_j_per_kg_k * (s.temperature_k - g.reference_temperature_k) +
           g.specific_r_j_per_kg_k * s.temperature_k;
}
} // namespace battery
#undef ORIFICE_HD
