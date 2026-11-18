#pragma once
#include <cmath>
#include <cstdint>
#ifdef __CUDACC__
#define HEAT_HD __host__ __device__
#else
#define HEAT_HD
#endif
namespace battery::mc_heat {
HEAT_HD inline std::uint64_t mix(std::uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
HEAT_HD inline double uniform(std::uint64_t seed, std::uint64_t step, int edge, int draw) {
    // Ordered keys: step and draw must not share a commutative XOR domain.
    const auto stream = mix(mix(seed + 0x9e3779b97f4a7c15ULL) + step);
    const auto lane = mix(stream + std::uint64_t(edge) + 0xd1b54a32d192ed03ULL);
    const auto bits = mix(lane + std::uint64_t(draw) + 0x94d049bb133111ebULL) >> 11;
    return (double(bits) + .5) * 0x1p-53;
}
// Frozen conductance/capacity pair solution. q_limit is the energy to equal
// temperatures; dt is seconds, not a fitted Monte Carlo clock.
HEAT_HD inline double mean_energy(double g, double delta_t, double q_limit, double dt) {
    return g > 0 && q_limit > 0 && dt > 0 ? -q_limit * expm1(-g * fabs(delta_t) * dt / q_limit) : 0.;
}
// Bounded stochastic quadrature: E[q]=mean and 0 <= q <= q_limit.
// This samples numerical transport, NOT microscopic equilibrium fluctuations.
HEAT_HD inline double sample(double mean, double q_limit, double u, double v) {
    if (!(q_limit > 0 && mean > 0))
        return 0.;
    const double quantum = q_limit / 32.;
    if (mean < .5 * quantum)
        return u < 2 * mean / quantum ? quantum * v : 0.;
    const double width = fmax(0., fmin(fmin(mean, q_limit - mean), .5 * quantum));
    return mean + (2 * u - 1) * width;
}
} // namespace battery::mc_heat
#undef HEAT_HD
