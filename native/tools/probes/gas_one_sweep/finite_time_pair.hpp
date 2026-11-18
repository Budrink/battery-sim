#pragma once
#include <cmath>

#ifdef __CUDACC__
#define PAIR_HD __host__ __device__
#else
#define PAIR_HD
#endif

namespace battery::one_sweep_probe {
// DIAGNOSTIC conditional mean, not a replacement for the production MC.
// Frozen directed jump rates: da/dt = -ab*a + ba*b, db/dt = -da/dt.
// This integrates arbitrarily many returns inside ONE pair in constant work.
// It does not approximate paths involving other edges, nonlinear pressure,
// Boltzmann fluctuation variance, chemistry, or momentum-memory evolution.
struct Transition {
    double ab = 0., ba = 0.;
    PAIR_HD double transfer(double a, double b) const { return ab * a - ba * b; }
    PAIR_HD void apply(double& a, double& b) const {
        const double q = transfer(a, b);
        a -= q;
        b += q;
    }
};

PAIR_HD inline Transition finite_time_pair(double ab, double ba, double dt) {
    const double rate = ab + ba;
    if (!(rate > 0. && dt > 0.)) return {};
    const double fraction = -expm1(-rate * dt);
    return {fraction * (ab / rate), fraction * (ba / rate)};
}
} // namespace battery::one_sweep_probe
#undef PAIR_HD
