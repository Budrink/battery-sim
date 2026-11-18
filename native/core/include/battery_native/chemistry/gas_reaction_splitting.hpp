#pragma once
#include "gas_local_reactor.hpp"
#include "reaction_transport_limits.hpp"

#ifdef __CUDACC__
#define GRS_HD __host__ __device__
#else
#define GRS_HD
#endif
namespace battery {
// Fast MC mode separates local reaction accuracy from whole-network coupling.
// The existing coarse-step setting explicitly opts into an approximate split.
// No chemistry-driven graph visits below the existing coarse time scale;
// transport itself still has its independent interval cap. Reference runs with
// minimum_step_s=0 retain the fully refined global coupling.
GRS_HD inline double mc_reaction_coupling_step(double requested, double interval,
                                               double coarse_step) {
    return coarse_step > 0. ? fmax(requested, fmin(coarse_step, interval)) : requested;
}

GRS_HD inline bool midpoint_adiabatic_reaction(kawasaki::Node& n, const GasCombustionLaw& law,
                                               const kawasaki::Settings& settings, double dt) {
    auto midpoint = n;
    if (!frozen_gas_combustion(midpoint, law, settings, dt / 2)) return false;
    auto local = law;
    local.rate_per_s = combustion_rate(law, kawasaki::temperature(midpoint, settings));
    local.activation_j_per_mol = 0.;
    local.ignition_temperature_k = 0.;
    return frozen_gas_combustion(n, local, settings, dt);
}

// No-film local reactor: exponential step doubling, independent of the gas
// graph. Frozen-k steps conserve sensible + chemical energy and oxygen exactly.
// Unlike thousands of whole-graph sweeps, refinement here touches only a node.
GRS_HD inline bool advance_adiabatic_reactor(kawasaki::Node& n, const GasCombustionLaw& law,
                                             const kawasaki::Settings& settings, double duration,
                                             double tolerance_k, unsigned* used) {
    *used = 0;
    if (!(combustion_available(n, law) > 0.) || !(law.rate_per_s > 0.) ||
        law.activation_j_per_mol == 0.)
        return frozen_gas_combustion(n, law, settings, duration);
    double elapsed = 0., h = duration;
    while (elapsed < duration) {
        h = fmin(h, duration - elapsed);
        if (!(h > 0.) || elapsed + h == elapsed || ++*used > 200000)
            return false;
        auto full = n, half = n;
        if (!midpoint_adiabatic_reaction(full, law, settings, h) ||
            !midpoint_adiabatic_reaction(half, law, settings, h / 2) ||
            !midpoint_adiabatic_reaction(half, law, settings, h / 2))
            return false;
        const double error = fmax(fabs(kawasaki::temperature(full, settings) -
                                      kawasaki::temperature(half, settings)) / tolerance_k,
                                  fabs(full.chemical - half.chemical) /
                                      (1e-10 + .001 * combustion_available(n, law)));
        if (!std::isfinite(error)) return false;
        if (error > 1.) { h *= fmax(.1, .8 / cbrt(error)); continue; }
        n = half;
        elapsed += h;
        h *= error > 0. ? fmin(2., .9 / cbrt(error)) : 2.;
    }
    return true;
}
} // namespace battery
#undef GRS_HD
