#pragma once
#include "battery_native/thermal/constitutive.hpp"
#include "battery_native/model/physics_modules.hpp"
#include <cmath>
#ifdef __CUDACC__
#define BN_PELTIER_HD __host__ __device__
#else
#define BN_PELTIER_HD
#endif

namespace battery {

// Reversible electrochemical Peltier / entropic heat module:
//   dQ_rev = d_q_signed * T * (dU_oc / dT)(SOC)
// Sign convention matches the solver current sign (I > 0 charging, I < 0 discharging):
// for dU_oc/dT > 0, discharging (I < 0) produces endothermic cooling (dQ_rev < 0) and
// charging (I > 0) produces exothermic heating (dQ_rev > 0).
// Paired with thermal EMF shift dE_th = (T - T_ref) * (dU_oc / dT)(SOC) in circuit branches.
BN_PELTIER_HD inline bool has_peltier_entropy_law(const ElectricalLaw& p) {
    return p.entropic_v_per_k != 0. || p.entropic_soc_response.count > 0;
}

BN_PELTIER_HD inline bool has_peltier_entropy(const ElectricalLaw& p, PhysicsModules modules = {}) {
    return modules.peltier_entropy && has_peltier_entropy_law(p);
}

BN_PELTIER_HD inline double initial_electrical_soc(const CellConfig& cell) {
    if (cell.conversion.enabled && cell.conversion.initial_charged_fraction > 0.)
        return fmin(1., fmax(0., cell.conversion.initial_charged_fraction));
    return fmin(1., fmax(0., cell.electrical.initial_soc_fraction));
}

BN_PELTIER_HD inline double entropic_dv_dt(const ElectricalLaw& p, double soc) {
    const double clamped = fmin(1., fmax(0., soc));
    return p.entropic_soc_response.count ? table_value(p.entropic_soc_response, clamped)
                                         : p.entropic_v_per_k;
}

BN_PELTIER_HD inline double peltier_max_abs_dv_dt(const ElectricalLaw& p) {
    if (!p.entropic_soc_response.count)
        return fabs(p.entropic_v_per_k);
    double bound = 0.;
    for (int k = 0; k < p.entropic_soc_response.count; ++k)
        bound = fmax(bound, fabs(p.entropic_soc_response.value[k]));
    return bound;
}

// Bound reversible charge transfer to [0, Q_nom] when nominal capacity is declared,
// preventing unphysical indefinite endothermic/exothermic pumping past empty or full SOC.
BN_PELTIER_HD inline double effective_peltier_charge_c(const ElectricalLaw& p, double soc0,
                                                       double signed_charge_c) {
    if (!(p.nominal_capacity_coulomb > 0.))
        return signed_charge_c;
    const double s0 = fmin(1., fmax(0., soc0));
    const double min_dq = -s0 * p.nominal_capacity_coulomb;
    const double max_dq = (1. - s0) * p.nominal_capacity_coulomb;
    return fmin(max_dq, fmax(min_dq, signed_charge_c));
}

BN_PELTIER_HD inline double advance_coulomb_soc(const ElectricalLaw& p, double soc0,
                                                double signed_charge_c) {
    const double s0 = fmin(1., fmax(0., soc0));
    if (!(p.nominal_capacity_coulomb > 0.))
        return s0;
    return fmin(1., fmax(0., s0 + signed_charge_c / p.nominal_capacity_coulomb));
}

// Midpoint-SOC reversible entropic heat on one volume at local temperature T [K].
BN_PELTIER_HD inline double peltier_reversible_heat_j(const ElectricalLaw& p, double soc0,
                                                      double signed_charge_c, double temperature_k,
                                                      PhysicsModules modules = {}) {
    if (!has_peltier_entropy(p, modules) || signed_charge_c == 0.)
        return 0.;
    const double dq = effective_peltier_charge_c(p, soc0, signed_charge_c);
    const double soc1 = advance_coulomb_soc(p, soc0, dq);
    const double dv_dt = entropic_dv_dt(p, .5 * (fmin(1., fmax(0., soc0)) + soc1));
    return dq * temperature_k * dv_dt;
}

BN_PELTIER_HD inline double peltier_thermal_emf_offset_v(const ElectricalLaw& p, double soc,
                                                         double temperature_k,
                                                         PhysicsModules modules = {}) {
    if (!has_peltier_entropy(p, modules))
        return 0.;
    return (temperature_k - p.reference_temperature_k) * entropic_dv_dt(p, soc);
}

BN_PELTIER_HD inline double peltier_power_bound_w(const ElectricalLaw& p, double max_abs_current_a,
                                                  double temperature_k, PhysicsModules modules = {}) {
    if (!has_peltier_entropy(p, modules) || !(max_abs_current_a > 0.))
        return 0.;
    return max_abs_current_a * fmax(0., temperature_k) * peltier_max_abs_dv_dt(p);
}

} // namespace battery
#undef BN_PELTIER_HD
