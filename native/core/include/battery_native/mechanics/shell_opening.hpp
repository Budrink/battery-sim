#pragma once
#include "battery_native/model/model.hpp"
#include "battery_native/mechanics/rupture_random.hpp"
#include <cmath>
#ifdef __CUDACC__
#define BATTERY_SHELL_HD __host__ __device__
#else
#define BATTERY_SHELL_HD
#endif
namespace battery {
// Independent histories: thermal weakening never creates an aperture by itself.
struct ShellDamageState {
    double bulk = 0., seam = 0., thermal = 0., failure_hazard = 0.;
    std::uint64_t rupture_events = 0;
};
BATTERY_SHELL_HD inline double shell_combined_damage(double thermal, double mechanical) {
    return thermal + (1. - thermal) * mechanical;
}
BATTERY_SHELL_HD inline double shell_material_damage(ShellDamageState d, double seam_fraction) {
    return shell_combined_damage(d.thermal, (1. - seam_fraction) * d.bulk + seam_fraction * d.seam);
}
inline ShellDamageState initial_shell_state(const Scenario& scenario, int object, int local_volume = -1) {
    ShellDamageState d;
    d.thermal = scenario.cells[object].initial_damage;
    for (const auto& c : scenario.gas_channels)
        if (c.shell_object == object && c.opening.enabled &&
            (c.shell_thermal_volume < 0 || c.shell_thermal_volume == local_volume))
            d.bulk = d.seam = c.opening.initial_mechanical_damage;
    return d;
}
BATTERY_SHELL_HD inline double shell_remaining_barrier(double damage) {
    // A degraded but still present barrier retains a residual resistance.
    return fmax(.01, 1. - damage);
}
// Fraction of a rectangular patch occupied by the panel's perimeter band.
inline double shell_seam_fraction(double u, double v, double du, double dv, double width, double height,
                                  double band) {
    if (band <= 0)
        return 0.;
    const double inner_u = fmax(0., fmin(u + du / 2, width / 2 - band) - fmax(u - du / 2, -width / 2 + band));
    const double inner_v =
        fmax(0., fmin(v + dv / 2, height / 2 - band) - fmax(v - dv / 2, -height / 2 + band));
    return fmin(1., fmax(0., 1 - inner_u * inner_v / (du * dv)));
}
// Constitutive closure only: no solver state, allocation, flow or CUDA launch.
BATTERY_SHELL_HD inline double shell_open_fraction(const ShellOpeningLaw&, double damage) {
    return fmin(1., fmax(0., damage));
}
} // namespace battery
#undef BATTERY_SHELL_HD
