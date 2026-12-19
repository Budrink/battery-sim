#pragma once
#include "battery_native/gas/transport/kawasaki_gas_math.hpp"
#include "battery_native/model/model.hpp"
#include <cfloat>

#ifdef __CUDACC__
#define AMBIENT_HD __host__ __device__
#else
#define AMBIENT_HD
#endif
namespace battery::gas_ambient {
namespace kg = kawasaki;
struct Transfer {
    double mass = 0., energy = 0., chemical = 0., oxidizer = 0.; // net outward
    double gross_in = 0., gross_out = 0., entropy = 0.;
};
AMBIENT_HD inline kg::Node reservoir(const GasAmbientBoundary& b, const kg::Settings& s) {
    const double mass = b.pressure_pa / (s.R * b.temperature_k);
    return {mass, mass * s.cv * b.temperature_k, 1., 0., 0., mass * b.oxidizer_mass_fraction};
}
// Implicit compressible orifice, bracketed by EXACT pressure equalization.
// Root solving is algebraic work, not hidden physical timesteps. Adiabatic outflow
// carries cp*T enthalpy; inflow carries the ambient donor's cp*T.
AMBIENT_HD inline void pressure_exchange(kg::Node& n, const GasAmbientBoundary& b, const kg::Settings& s,
                                         double dt, Transfer& transfer) {
    if (!(b.area_m2 > 0. && b.discharge_coefficient > 0. && dt > 0.))
        return;
    const double p = kg::pressure(n, s);
    if (b.relief_pressure_pa > 0. && p <= b.relief_pressure_pa)
        return;
    if (p == b.pressure_pa)
        return;
    const bool outward = p > b.pressure_pa;
    const double gamma = 1. + s.R / s.cv;
    const double cap = outward
                           ? -n.mass * expm1(log(b.pressure_pa / p) / gamma)
                           : (b.pressure_pa * n.volume / s.R - n.energy / s.cv) / (gamma * b.temperature_k);
    if (!(cap > 0.))
        return;
    double low = 0., high = cap, dm = cap / 2.;
    const double a = (gamma - 1.) / gamma;
    const double critical_log = log(2. / (gamma + 1.)) / a;
    const double choked_f2 = gamma * exp((gamma + 1.) / (gamma - 1.) * log(2. / (gamma + 1.)));
    const double initial_log_ratio = log1p((b.pressure_pa - p) / p);
    const double pressure_per_mass = gamma * s.R * b.temperature_k / n.volume;
    const double scale = b.area_m2 * b.discharge_coefficient * (outward ? p : b.pressure_pa) /
                         sqrt(s.R * (outward ? kg::temperature(n, s) : b.temperature_k));
    // Same backward-Euler orifice root, with its analytical derivative.
    // Keep the bracket: Newton must never overdraw the equalizing inventory.
    for (int k = 0; k < 64; ++k) {
        // Pure gas has P/P0=(m/m0)^gamma on adiabatic outflow.
        // Evaluate the very same orifice law directly, sharing its logarithm
        // with the derivative instead of rebuilding two Nodes and recomputing
        // gamma, critical pressure, temperature and powers every iteration.
        const double log_remaining = outward ? log1p(-dm / n.mass) : 0.;
        const double pp = outward ? p * exp(gamma * log_remaining) : p + pressure_per_mass * dm;
        const double lr = outward ? initial_log_ratio - gamma * log_remaining
                                  : log1p((pp - b.pressure_pa) / b.pressure_pa);
        double h = 0., f2 = 0.;
        if (lr <= critical_log) {
            f2 = choked_f2;
        } else if (lr < 0.) {
            const double missing = -expm1(a * lr);
            f2 = 2. / a * exp(2. / gamma * lr) * missing;
            h = 2. / gamma - a * (1. - missing) / missing;
        }
        const double flow = scale * exp(.5 * (gamma + 1.) * log_remaining) * sqrt(f2);
        const double residual = dm - dt * flow;
        if (residual < 0.)
            low = dm;
        else
            high = dm;
        double slope = 1.;
        if (flow > 0.) {
            const double dlog = outward
                ? (-.5 * (gamma + 1.) + .5 * gamma * h) / (n.mass - dm)
                : .5 * h * pressure_per_mass / pp;
            slope -= dt * flow * dlog;
        }
        // Pressure is reconstructed from finite-precision inventories. Near
        // equilibrium cap may be smaller than one inventory ulp: demanding
        // relative accuracy in cap then only repeats indistinguishable probes.
        const double resolution = 4. * DBL_EPSILON * fmax(n.mass, cap);
        if (high - low <= resolution ||
            (flow > 0. && fabs(residual) / slope <= resolution))
            break;
        const double proposal = dm - residual / slope;
        const double next = proposal > low && proposal < high ? proposal : (low + high) / 2.;
        if (next == dm) break;
        dm = next;
    }
    if (outward) {
        const double remaining = 1. - dm / n.mass;
        n.energy -= kg::packet_energy(n, dm, s);
        n.mass -= dm;
        n.chemical *= remaining;
        n.oxidizer *= remaining;
        n.vapor *= remaining;
        n.latent *= remaining;
        transfer.gross_out += dm;
    } else {
        n.mass += dm;
        n.energy += (s.cv + s.R) * b.temperature_k * dm;
        n.oxidizer += b.oxidizer_mass_fraction * dm;
        transfer.gross_in += dm;
    }
}
// Buoyancy-driven bidirectional exchange through a single open aperture (Epstein 1988):
// hot cavity gas rises out while cool ambient air (with fresh O2) enters through the same opening.
// Strictly zero at thermal equilibrium (T_in == T_amb) and on closed pressure-relief valves.
AMBIENT_HD inline double buoyancy_exchange_flow(const kg::Node& n, const GasAmbientBoundary& b,
                                                const kg::Settings& s) {
    if (!(b.buoyancy_exchange_coefficient > 0. && b.area_m2 > 0. && b.discharge_coefficient > 0. &&
          b.relief_pressure_pa == 0.))
        return 0.;
    const double t_in = kg::temperature(n, s);
    if (!(t_in > 0. && b.temperature_k > 0.))
        return 0.;
    const double dt_abs = fabs(t_in - b.temperature_k);
    if (!(dt_abs > 0.))
        return 0.;
    const double d_eq =
        b.buoyancy_length_m > 0. ? b.buoyancy_length_m : sqrt(4. * b.area_m2 / 3.14159265358979323846);
    const double drho_over_rho = 2. * dt_abs / (t_in + b.temperature_k);
    return b.buoyancy_exchange_coefficient * b.discharge_coefficient * b.area_m2 *
           sqrt(9.80665 * d_eq * drho_over_rho);
}
// Throughflow/entrainment at an OPEN external surface, not a heat-only sink.
// Equal mass enters/leaves; composition relaxes at mdot/m and sensible energy
// at gamma*mdot/m because exhaust/inlet transport ENTHALPY, not cv*T packets.
AMBIENT_HD inline void renew(kg::Node& n, const GasAmbientBoundary& b, const kg::Settings& s, double dt,
                             Transfer& transfer) {
    const double flow = b.renewal_flow_m3_s + buoyancy_exchange_flow(n, b, s);
    const double mdot = flow * b.pressure_pa / (s.R * b.temperature_k);
    if (!(mdot > 0. && dt > 0.))
        return;
    const double turnover = mdot * dt / n.mass;
    const double fraction = -expm1(-turnover), thermal = -expm1(-(1. + s.R / s.cv) * turnover);
    n.energy += (n.mass * s.cv * b.temperature_k - n.energy) * thermal;
    n.chemical *= 1. - fraction;
    n.oxidizer += (n.mass * b.oxidizer_mass_fraction - n.oxidizer) * fraction;
    n.vapor *= 1. - fraction;
    n.latent *= 1. - fraction;
    transfer.gross_in += mdot * dt;
    transfer.gross_out += mdot * dt;
}
AMBIENT_HD inline bool apply(kg::Node& n, const GasAmbientBoundary& b, const kg::Settings& s,
                             double reference_k, double dt, Transfer& out) {
    out = {};
    if (!b.enabled || !(dt > 0.) || (b.area_m2 == 0. && b.renewal_flow_m3_s == 0.))
        return true;
    if (n.solid_capacity != 0.)
        return false;
    const auto before = n;
    pressure_exchange(n, b, s, dt / 2., out);
    renew(n, b, s, dt, out);
    pressure_exchange(n, b, s, dt / 2., out);
    out.mass = before.mass - n.mass;
    out.chemical = before.chemical - n.chemical;
    out.oxidizer = before.oxidizer - n.oxidizer;
    // Same reference convention as native export; latent travels with vapor.
    out.energy = before.mass * s.cv * (kg::temperature(before, s) - reference_k) + before.latent -
                 (n.mass * s.cv * (kg::temperature(n, s) - reference_k) + n.latent);
    const double absolute_out = before.energy - n.energy;
    const double sa = s.cv * log(b.temperature_k) + s.R * log(s.R * b.temperature_k / b.pressure_pa);
    out.entropy = kg::entropy(n, s) - kg::entropy(before, s) + absolute_out / b.temperature_k -
                  (s.cv + s.R - sa) * out.mass;
    return std::isfinite(n.energy) && n.energy > 0. && n.mass > 0. && n.chemical >= 0. && n.oxidizer >= 0. &&
           n.vapor >= 0. && n.oxidizer + n.vapor <= n.mass + 1e-14 && n.latent >= 0. &&
           out.entropy >= -1e-10 * fmax(1., fabs(kg::entropy(before, s)));
}
} // namespace battery::gas_ambient
#undef AMBIENT_HD
