#pragma once
#include "battery_native/model/model.hpp"
#include "battery_native/model/physics_modules.hpp"
#include <cmath>
#ifdef __CUDACC__
#define AGING_HD __host__ __device__
#else
#define AGING_HD
#endif
namespace battery {
// Physical-time R1 hazard. Positive terminal current means charging. Use the
// accepted positive-current integral / dt, never abs(I), a source setpoint or
// net charge across a sign reversal. Qnom is the ORIGINAL rated capacity.
// Applying this rate to the finite healthy stock gives H=H0 exp(-epsilon Q+/Qnom).
// It neither stores electrical work nor creates a separate heat source.
AGING_HD inline double charge_degradation_rate(const ConversionLaw& c, const ElectricalLaw& e,
                                               double positive_current_a, PhysicsModules modules = {}) {
    if (!modules.charge_aging || !c.enabled || !e.enabled ||
        !(c.charge_degradation_per_nominal_charge > 0.) || !(e.nominal_capacity_coulomb > 0.))
        return 0.;
    return c.charge_degradation_per_nominal_charge * fmax(0., positive_current_a) /
           e.nominal_capacity_coulomb;
}
} // namespace battery
#undef AGING_HD
