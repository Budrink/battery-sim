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

AGING_HD inline double cyclic_aging_stress(const CyclicAgingLaw& law, double temp_k, double c_rate, bool charging) {
    if (!law.enabled) return 0.;
    constexpr double kGasR = 8.314462618;
    const double t_safe = fmax(220.0, temp_k);
    const double t_ref = fmax(220.0, law.reference_temperature_k);
    const double arg = fmin(5.0, fmax(-2.5, (law.activation_energy_j_per_mol / kGasR) * (1.0 / t_ref - 1.0 / t_safe)));
    const double arr = exp(arg);
    const double c_ref = fmax(0.05, law.reference_c_rate);
    const double c_fac = pow(fmax(0.15, c_rate) / c_ref, law.c_rate_exponent);
    double stress = arr * c_fac;
    if (charging && law.cold_plating_rate_per_c > 0. && t_safe < law.cold_plating_temp_k && c_rate > 0.05) {
        const double cold_arg = fmin(
            4.0, (law.cold_plating_activation_j_per_mol / kGasR) * (1.0 / t_safe - 1.0 / law.cold_plating_temp_k));
        stress += law.cold_plating_rate_per_c * (c_rate / c_ref) * exp(cold_arg);
    }
    return fmax(0., stress);
}

AGING_HD inline double evaluate_cyclic_aging_soh(const CyclicAgingLaw& law, double x_sei, double x_knee) {
    if (!law.enabled) return 1.0;
    double loss_log = 0.;
    if (law.sei_prefactor > 0. && x_sei > 0.)
        loss_log += law.sei_prefactor * pow(x_sei, law.sei_exponent);
    if (law.knee_cycles > 0. && law.knee_exponent > 0. && x_knee > 0.)
        loss_log += pow(x_knee / law.knee_cycles, law.knee_exponent);
    return exp(-fmax(0., loss_log));
}

AGING_HD inline double advance_cyclic_aging(const CyclicAgingLaw& law, double& x_sei, double& x_knee,
                                            double d_fec, double temp_k, double c_rate, bool charging) {
    if (!law.enabled || !(d_fec > 0.))
        return evaluate_cyclic_aging_soh(law, x_sei, x_knee);
    const double stress = cyclic_aging_stress(law, temp_k, c_rate, charging);
    const double z = fmax(0.25, law.sei_exponent);
    x_sei += d_fec * pow(fmax(0., stress), 1.0 / z);
    x_knee += d_fec * stress;
    return evaluate_cyclic_aging_soh(law, x_sei, x_knee);
}

AGING_HD inline void initialize_cyclic_aging_dose(const CyclicAgingLaw& law, double initial_age_fraction,
                                                  double& x_sei, double& x_knee) {
    x_sei = 0.;
    x_knee = 0.;
    if (!law.enabled || !(initial_age_fraction > 1e-9)) return;
    const double target_soh = fmax(0.05, fmin(0.999999, 1.0 - initial_age_fraction));
    double lo = 0., hi = 100.0;
    for (int k = 0; k < 20 && evaluate_cyclic_aging_soh(law, hi, hi) > target_soh; ++k)
        hi *= 2.0;
    for (int it = 0; it < 40; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (evaluate_cyclic_aging_soh(law, mid, mid) > target_soh)
            lo = mid;
        else
            hi = mid;
    }
    x_sei = 0.5 * (lo + hi);
    x_knee = x_sei;
}
} // namespace battery
#undef AGING_HD
