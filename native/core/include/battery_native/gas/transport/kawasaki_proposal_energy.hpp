#pragma once
#include "kawasaki_gas_math.hpp"
#include <cfloat>
#ifdef __CUDACC__
#define KPE_HD __host__ __device__
#else
#define KPE_HD
#endif
namespace battery::kawasaki {
// Coarse-parcel Boltzmann weight: one random trial represents the parcel.
// Use SPECIFIC entropy (J/kg/K), not the extensive macrostate entropy / kB.
// Equivalently epsilon_barrier=-T*delta_s and exp(-epsilon_barrier/(R*T)).
// This intentional numerical noise is not literal molecular fluctuation of the
// entire cell. No adjustable noise scale, entropy sign veto, or clock repair.
KPE_HD inline bool boltzmann_accept(double specific_entropy_j_kg_k, double gas_constant_j_kg_k,
                                  double uniform) {
    return gas_constant_j_kg_k > 0. && uniform > 0. && uniform < 1. &&
           log(uniform) < specific_entropy_j_kg_k / gas_constant_j_kg_k;
}
struct EntropyChange {
    double value = 0., roundoff = 0.;
    KPE_HD bool admissible() const { return value >= -roundoff; }
};
// Entropy of a proposed parcel, evaluated as increments. Subtracting the total
// entropy of a large reservoir before/after a microscopic transfer destroys
// the probability exponent for a thin passage at small pressure drop.
KPE_HD inline EntropyChange parcel_entropy_change(const Node& a, const Node& b, double mass,
                                                 double enthalpy, double release, const Settings& s) {
    const double ca = a.solid_capacity + s.cv * a.mass;
    const double cb = b.solid_capacity + s.cv * b.mass;
    const double dc = s.cv * mass;
    const double ea = .5 * release - enthalpy, eb = .5 * release + enthalpy;
    if (!(mass > 0. && mass < a.mass && a.energy + ea > 0. && b.energy + eb > 0.))
        return {-INFINITY, 0.};
    const double terms[] = {
        dc * log(temperature(b, s) / temperature(a, s)),
        mass * s.R * log((b.volume / b.mass) / (a.volume / a.mass)),
        (ca - dc) * (log1p(ea / a.energy) - log1p(-dc / ca)),
        (cb + dc) * (log1p(eb / b.energy) - log1p(dc / cb)),
        -s.R * (a.mass - mass) * log1p(-mass / a.mass),
        -s.R * (b.mass + mass) * log1p(mass / b.mass),
    };
    EntropyChange result;
    for (double term : terms) {
        result.value += term;
        result.roundoff += fabs(term);
    }
    result.roundoff *= 64. * DBL_EPSILON;
    return result;
}
} // namespace battery::kawasaki
#undef KPE_HD
