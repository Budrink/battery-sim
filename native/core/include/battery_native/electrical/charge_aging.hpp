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

AGING_HD inline double compute_plating_stress(const CyclicAgingLaw& law, double t_safe, double c_rate, bool charging) {
    if (!charging || !(c_rate > 0.05))
        return 0.;
    constexpr double kGasR = 8.314462618;
    const double t_ref = fmax(220.0, law.reference_temperature_k);
    const double c_ref = fmax(0.05, law.reference_c_rate);
    double s_plate = 0.;
    if (law.cold_plating_rate_per_c > 0. && t_safe < law.cold_plating_temp_k) {
        const double cold_arg = fmin(
            4.0, (law.cold_plating_activation_j_per_mol / kGasR) * (1.0 / t_safe - 1.0 / law.cold_plating_temp_k));
        s_plate += law.cold_plating_rate_per_c * (c_rate / c_ref) * exp(cold_arg);
    }
    if (law.high_c_plating_onset_c_ref > 0. && law.high_c_plating_rate > 0.) {
        const double diff_arg = fmin(
            4.0, fmax(-4.0, (law.high_c_plating_activation_j_per_mol / kGasR) * (1.0 / t_ref - 1.0 / t_safe)));
        const double c_crit = fmax(0.05, law.high_c_plating_onset_c_ref * exp(diff_arg));
        if (c_rate > c_crit) {
            const double u = (c_rate - c_crit) / c_crit;
            s_plate += law.high_c_plating_rate * pow(u, fmax(0.5, law.high_c_plating_exponent));
        }
    }
    return fmax(0., s_plate);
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
    const double stress = arr * c_fac + compute_plating_stress(law, t_safe, c_rate, charging);
    return fmax(0., stress);
}

struct CyclicLogLosses {
    double sei = 0.;
    double knee = 0.;
    double cal = 0.;
    AGING_HD double total() const { return sei + knee + cal; }
};

AGING_HD inline CyclicLogLosses evaluate_cyclic_aging_log_losses(const CyclicAgingLaw& law, double x_sei,
                                                                 double x_knee, double x_cal = 0.) {
    CyclicLogLosses l{};
    if (!law.enabled) return l;
    if (law.sei_prefactor > 0. && x_sei > 0.)
        l.sei = law.sei_prefactor * pow(x_sei, fmax(0.25, law.sei_exponent));
    if (law.knee_cycles > 0. && law.knee_exponent > 0. && x_knee > 0.)
        l.knee = pow(x_knee / law.knee_cycles, law.knee_exponent);
    if (law.calendar_prefactor > 0. && x_cal > 0.)
        l.cal = law.calendar_prefactor * pow(x_cal, fmax(0.25, law.calendar_exponent));
    return l;
}

AGING_HD inline double evaluate_cyclic_aging_soh(const CyclicAgingLaw& law, double x_sei, double x_knee,
                                                 double x_cal = 0.) {
    if (!law.enabled) return 1.0;
    const auto l = evaluate_cyclic_aging_log_losses(law, x_sei, x_knee, x_cal);
    return exp(-fmax(0., l.total()));
}

struct DegradationBreakdown {
    double sei = 0.;         // Anode SEI growth (LLI) capacity loss fraction [0..1]
    double plating = 0.;     // Cold/high-C lithium plating capacity loss fraction [0..1]
    double electrolyte = 0.; // High-T electrolyte decomposition / dry-out loss fraction [0..1]
    double lam = 0.;         // Mechanical active material loss / cracking fraction [0..1]
    AGING_HD double total() const { return sei + plating + electrolyte + lam; }
};

AGING_HD inline double advance_cyclic_aging_decomposed(const CyclicAgingLaw& law, double& x_sei, double& x_knee,
                                                       DegradationBreakdown& bd, double d_fec, double temp_k,
                                                       double c_rate, bool charging,
                                                       double* plating_step_out = nullptr,
                                                       double* x_cal_io = nullptr,
                                                       double dt_s = 0.) {
    if (plating_step_out) *plating_step_out = 0.;
    const double x_cal_init = x_cal_io ? *x_cal_io : 0.;
    const bool has_cyclic = d_fec > 0.;
    const bool has_cal = (x_cal_io != nullptr) && (dt_s > 0.) && (law.calendar_prefactor > 0.);
    if (!law.enabled || (!has_cyclic && !has_cal))
        return evaluate_cyclic_aging_soh(law, x_sei, x_knee, x_cal_init);

    constexpr double kGasR = 8.314462618;
    const double t_safe = fmax(220.0, temp_k);
    const double t_ref = fmax(220.0, law.reference_temperature_k);
    const double c_ref = fmax(0.05, law.reference_c_rate);

    const auto l_before = evaluate_cyclic_aging_log_losses(law, x_sei, x_knee, x_cal_init);
    const double soh_before = exp(-fmax(0., l_before.total()));

    double s_plate = 0.;
    double stress = 0.;
    double knee_plate = 0.;
    double stress_knee = 0.;
    if (has_cyclic) {
        const double arg = fmin(5.0, fmax(-2.5, (law.activation_energy_j_per_mol / kGasR) * (1.0 / t_ref - 1.0 / t_safe)));
        const double s_base = exp(arg) * pow(fmax(0.15, c_rate) / c_ref, law.c_rate_exponent);
        s_plate = compute_plating_stress(law, t_safe, c_rate, charging);
        stress = fmax(0., s_base + s_plate);
        knee_plate = fmax(1.0, law.plating_knee_gain) * s_plate;
        stress_knee = fmax(0., s_base + knee_plate);

        const double z = fmax(0.25, law.sei_exponent);
        x_sei += d_fec * pow(stress, 1.0 / z);
        x_knee += d_fec * stress_knee;
    }

    if (has_cal) {
        const double cal_arg =
            fmin(5.0, fmax(-3.0, (law.calendar_activation_j_per_mol / kGasR) * (1.0 / t_ref - 1.0 / t_safe)));
        const double s_cal = exp(cal_arg);
        const double z_cal = fmax(0.25, law.calendar_exponent);
        *x_cal_io += (dt_s / 86400.0) * pow(s_cal, 1.0 / z_cal);
    }

    const double x_cal_after = x_cal_io ? *x_cal_io : 0.;
    const auto l_after = evaluate_cyclic_aging_log_losses(law, x_sei, x_knee, x_cal_after);
    const double soh_after = exp(-fmax(0., l_after.total()));
    const double d_loss = fmax(0., soh_before - soh_after);
    if (d_loss <= 0.)
        return soh_after;

    const double dl_pre = fmax(0., l_after.sei - l_before.sei);
    const double dl_knee = fmax(0., l_after.knee - l_before.knee);
    const double dl_cal = fmax(0., l_after.cal - l_before.cal);
    const double dl_sum = dl_pre + dl_knee + dl_cal;
    const double frac_pre = dl_sum > 1e-18 ? fmin(1., fmax(0., dl_pre / dl_sum)) : 0.;
    const double frac_knee = dl_sum > 1e-18 ? fmin(1., fmax(0., dl_knee / dl_sum)) : 0.;
    const double frac_cal = fmax(0., 1.0 - frac_pre - frac_knee);

    // 1. Plating share comes strictly from cold/high-C plating stress during charging.
    const double w_plate_pre = stress > 1e-18 ? fmin(1., fmax(0., s_plate / stress)) : 0.;
    const double w_plate_knee = stress_knee > 1e-18 ? fmin(1., fmax(0., knee_plate / stress_knee)) : 0.;
    const double d_loss_pre_tot = d_loss * frac_pre;
    const double d_loss_knee_tot = d_loss * frac_knee;
    const double d_loss_cal_tot = d_loss * frac_cal;
    const double d_plate = d_loss_pre_tot * w_plate_pre + d_loss_knee_tot * w_plate_knee;

    // 2. Non-plating pre-knee loss splits across SEI, high-T electrolyte dry-out, and mechanical LAM.
    const double d_pre = d_loss_pre_tot * (1.0 - w_plate_pre);
    const double d_knee = d_loss_knee_tot * (1.0 - w_plate_knee);

    const double ea_diff = fmax(0., law.electrolyte_activation_j_per_mol - law.activation_energy_j_per_mol);
    const double elec_t_boost = exp(fmin(4.5, fmax(-2.5, (ea_diff / kGasR) * (1.0 / t_ref - 1.0 / t_safe))));
    const double lam_c_boost = pow(fmax(0.2, c_rate) / c_ref, 0.45);
    const double w_elec_raw = fmax(0., law.electrolyte_base_fraction) * elec_t_boost;
    const double w_lam_raw = fmax(0., law.lam_base_fraction) * lam_c_boost;
    const double w_sei_raw = fmax(0.05, 1.0 - fmin(0.85, law.lam_base_fraction + law.electrolyte_base_fraction));
    const double w_pre_sum = w_sei_raw + w_elec_raw + w_lam_raw;

    // Calendar storage grows anode SEI and high-T electrolyte side-products (zero plating / zero LAM).
    const double w_cal_sum = w_sei_raw + w_elec_raw;
    const double d_sei = d_pre * (w_sei_raw / w_pre_sum) + d_loss_cal_tot * (w_sei_raw / w_cal_sum);
    const double d_elec_pre = d_pre * (w_elec_raw / w_pre_sum) + d_loss_cal_tot * (w_elec_raw / w_cal_sum);
    const double d_lam_pre = d_pre * (w_lam_raw / w_pre_sum);

    // 3. Late-life knee splits between electrolyte dry-out and active material cracking (LAM).
    const double f_knee_elec = fmin(1., fmax(0., law.knee_electrolyte_fraction));
    const double d_elec = d_elec_pre + d_knee * f_knee_elec;
    const double d_lam = d_lam_pre + d_knee * (1.0 - f_knee_elec);

    bd.sei += d_sei;
    bd.plating += d_plate;
    bd.electrolyte += d_elec;
    bd.lam += d_lam;
    if (plating_step_out) *plating_step_out = d_plate;
    return soh_after;
}

AGING_HD inline double advance_calendar_aging_decomposed(const CyclicAgingLaw& law, double x_sei, double x_knee,
                                                         double& x_cal, DegradationBreakdown& bd, double dt_s,
                                                         double temp_k) {
    double xs = x_sei;
    double xk = x_knee;
    return advance_cyclic_aging_decomposed(law, xs, xk, bd, 0., temp_k, 0., false, nullptr, &x_cal, dt_s);
}

AGING_HD inline void initialize_degradation_breakdown(const CyclicAgingLaw& law, double initial_age_fraction,
                                                      DegradationBreakdown& bd) {
    bd = {};
    if (!(initial_age_fraction > 1e-12))
        return;
    const double f_lam = fmin(0.5, fmax(0., law.lam_base_fraction));
    const double f_elec = fmin(0.4, fmax(0., law.electrolyte_base_fraction));
    const double f_sei = fmax(0.1, 1.0 - f_lam - f_elec);
    const double s = f_sei + f_lam + f_elec;
    bd.sei = initial_age_fraction * (f_sei / s);
    bd.lam = initial_age_fraction * (f_lam / s);
    bd.electrolyte = initial_age_fraction * (f_elec / s);
    bd.plating = 0.;
}

AGING_HD inline double advance_cyclic_aging(const CyclicAgingLaw& law, double& x_sei, double& x_knee,
                                            double d_fec, double temp_k, double c_rate, bool charging) {
    DegradationBreakdown unused{};
    return advance_cyclic_aging_decomposed(law, x_sei, x_knee, unused, d_fec, temp_k, c_rate, charging);
}

AGING_HD inline void initialize_cyclic_aging_dose(const CyclicAgingLaw& law, double initial_age_fraction,
                                                  double& x_sei, double& x_knee, double* x_cal_out = nullptr) {
    x_sei = 0.;
    x_knee = 0.;
    if (x_cal_out) *x_cal_out = 0.;
    if (!law.enabled || !(initial_age_fraction > 1e-9)) return;
    const double target_soh = fmax(0.05, fmin(0.999999, 1.0 - initial_age_fraction));
    const bool has_cyclic_term =
        (law.sei_prefactor > 0.) || (law.knee_cycles > 0. && law.knee_exponent > 0.);
    if (!has_cyclic_term) {
        if (x_cal_out && law.calendar_prefactor > 0.) {
            const double target_loss = -log(target_soh);
            const double z_cal = fmax(0.25, law.calendar_exponent);
            *x_cal_out = pow(target_loss / law.calendar_prefactor, 1.0 / z_cal);
        }
        return;
    }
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
