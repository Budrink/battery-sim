#pragma once
#include "battery_native/electrical/drive_profile.hpp"
#include "battery_native/model/physics_modules.hpp"
#include <cmath>
#ifdef __CUDACC__
#define BN_RC_HD __host__ __device__
#else
#define BN_RC_HD
#endif

namespace battery {

// Intrinsic material-law check (for checkpoint schema / invariant binding).
BN_RC_HD inline bool has_rc_relaxation_law(const ElectricalLaw& p) {
    return p.polarization_resistance_fraction > 0. && p.polarization_tau_s > 0.;
}

// Active runtime check: when modules.rc_relaxation is false, the cell collapses
// cleanly to pure instantaneous DC resistance R_tot = R0 + R1 without editing presets.
BN_RC_HD inline bool has_rc_relaxation(const ElectricalLaw& p, PhysicsModules modules = {}) {
    return modules.rc_relaxation && has_rc_relaxation_law(p);
}

BN_RC_HD inline double rc_phi1(double x) {
    return x < 1e-3 ? 1. - x * (.5 - x * (1. / 6. - x * (1. / 24. - x / 120.))) : -expm1(-x) / x;
}

BN_RC_HD inline double rc_phi2(double x) {
    return x < 2e-3 ? .5 - x * (1. / 6. - x * (1. / 24. - x * (1. / 120. - x / 720.)))
                    : (1. - rc_phi1(x)) / x;
}

// Exact solution of tau * dz/dt + z = I(t) and integral(z(t)^2 dt) on one linear
// current segment [0, h] with I(0)=a, I(h)=b. Smooth and cancellation-free for all h/tau >= 0.
BN_RC_HD inline void rc_linear_segment(double z0, double a, double b, double h, double tau,
                                       double& z_end, double& z2_int) {
    if (!(h > 0.)) {
        z_end = z0;
        z2_int = 0.;
        return;
    }
    const double x = h / tau;
    const double ex = exp(-x);
    const double p1 = rc_phi1(x), p1_2x = rc_phi1(2. * x), p2 = rc_phi2(x);
    z_end = ex * z0 + (p1 - ex) * a + (1. - p1) * b;
    const double d0 = z0 - a, d1 = b - a;
    const double g01 = p1, g11 = p1_2x, g02 = .5 - p2;
    const double g12 =
        x < 2e-3 ? x * (1. / 6. - x * (1. / 6. - x * (11. / 120. - x * (13. / 360. - x * 19. / 1680.))))
                 : (p1_2x - ex) / x;
    const double g22 =
        x < 2e-2 ? x * x *
                       (1. / 20. -
                        x * (1. / 36. - x * (5. / 504. - x * (1. / 360. - x * (17. / 25920. - x * 31. / 226800.)))))
                 : 1. / 3. - 1. / x + (1. - 2. * ex + p1_2x) / (x * x);
    z2_int = fmax(0., h * (a * a + d0 * d0 * g11 + d1 * d1 * g22 +
                           2. * (a * d0 * g01 + a * d1 * g02 + d0 * d1 * g12)));
}

struct RcInterval {
    double z_end_a = 0., i2_a2_s = 0., z2_a2_s = 0., effective_i2_a2_s = 0.;
    double normalized_delta_energy_a2_s = 0.;
};

BN_RC_HD inline RcInterval rc_current_interval(const ElectricalLaw& p, CurrentView v, double z0,
                                               double time, double duration, PhysicsModules modules = {}) {
    RcInterval out;
    if (!(duration > 0.)) {
        out.z_end_a = has_rc_relaxation(p, modules) ? z0 : 0.;
        return out;
    }
    if (!has_rc_relaxation(p, modules)) {
        const double i2 = squared_current_integral(p, v, time, duration);
        out.i2_a2_s = out.z2_a2_s = out.effective_i2_a2_s = i2;
        return out;
    }
    const double alpha = p.polarization_resistance_fraction, tau = p.polarization_tau_s;
    double z = z0;
    if (!v.count) {
        double z2 = 0.;
        rc_linear_segment(z, p.current_a, p.current_a, duration, tau, z, z2);
        out.i2_a2_s = p.current_a * p.current_a * duration;
        out.z2_a2_s = z2;
    } else {
        const double end = time + duration;
        int i = current_segment(v, time);
        while (time < end) {
            double next = end;
            if (time < v.points[0].time_s)
                next = fmin(end, v.points[0].time_s);
            else if (i + 1 < v.count && v.points[i + 1].time_s > time)
                next = fmin(end, v.points[i + 1].time_s);
            const double h = next - time;
            const double a = current_at(p, v, time), b = current_at(p, v, next);
            out.i2_a2_s += h * (a * a + a * b + b * b) / 3.;
            double seg_z2 = 0.;
            rc_linear_segment(z, a, b, h, tau, z, seg_z2);
            out.z2_a2_s += seg_z2;
            time = next;
            if (i + 1 < v.count && time >= v.points[i + 1].time_s)
                ++i;
        }
    }
    out.z_end_a = z;
    out.effective_i2_a2_s = (1. - alpha) * out.i2_a2_s + alpha * out.z2_a2_s;
    out.normalized_delta_energy_a2_s = .5 * alpha * tau * (z * z - z0 * z0);
    return out;
}

struct RcBranchEquivalence {
    double resistance_ohm = 0.;
    double emf_offset_v = 0.;
};

// Step-averaged Thevenin equivalent for MNA circuit solves over [t, t + dt]:
// <V_drop> = R_eff(dt) * I + V_hist(dt). At dt -> 0, R_eff = R0, V_hist = R1 * z0;
// at dt >> tau, R_eff -> R_tot, V_hist -> 0.
BN_RC_HD inline RcBranchEquivalence rc_circuit_branch_equivalence(const ElectricalLaw& p, double r_tot,
                                                                  double z0, double interval_s,
                                                                  PhysicsModules modules = {}) {
    if (!has_rc_relaxation(p, modules))
        return {r_tot, 0.};
    const double alpha = p.polarization_resistance_fraction;
    const double p1 = interval_s > 0. ? rc_phi1(interval_s / p.polarization_tau_s) : 1.;
    return {((1. - alpha) + (1. - p1) * alpha) * r_tot, p1 * alpha * r_tot * z0};
}

} // namespace battery
#undef BN_RC_HD
