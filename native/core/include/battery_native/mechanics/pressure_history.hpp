#pragma once
#include <cmath>
#ifdef __CUDACC__
#define SHELL_PRESSURE_HD __host__ __device__
#else
#define SHELL_PRESSURE_HD
#endif
namespace battery {
// Causal exponential time average, exact for a constant load over dt.
// tau is a declared diagnostic response time, not a fitted strength or a
// number of solver iterations. No clipping before averaging: inward pressure
// excursions must cancel outward ones instead of rectifying MC noise.
SHELL_PRESSURE_HD inline double advance_shell_pressure(double previous, double sample,
                                                        double dt, double tau) {
    if (!(tau > 0.)) return sample;
    return previous + (sample - previous) * (-expm1(-dt / tau));
}
template<class Channel, class Gas>
SHELL_PRESSURE_HD inline double shell_pressure_difference(const Channel& c, const Gas* gas,
                                                          const double* history) {
    const double from = history ? history[c.from] : gas[c.from].pressure_pa;
    const double to = c.to < 0 ? c.outside_pressure
                              : history ? history[c.to] : gas[c.to].pressure_pa;
    return from - to;
}
} // namespace battery
#undef SHELL_PRESSURE_HD
