#pragma once
#include <array>
#include <algorithm>
#include <cmath>
#include <stdexcept>

// Independent continuum reference. No production flow, energy packet,
// conductivity evaluator or transport solver is called here.
namespace coupled_reference {
constexpr double cv = 1000., R = 287., gamma = 1.287, cp = 1287.;
constexpr double volume = 1e-6, solid_capacity = .003, duration = .02;
constexpr double film0 = .02, film1 = .002, solid_g = .01, aperture = 2e-8;
// [m0, m1, Ugas0, Ugas1, Usolid0, Usolid1]; energies are absolute sensible energy.
using State = std::array<double, 6>;
inline State initial() {
    const double a = 3e5 * volume / (R * 650.), b = 1e4 * volume / (R * 300.);
    return {a, b, a * cv * 650., b * cv * 300., solid_capacity * 450., solid_capacity * 320.};
}
inline std::array<double, 4> temperatures(const State& y) {
    return {y[2] / (cv * y[0]), y[3] / (cv * y[1]), y[4] / solid_capacity, y[5] / solid_capacity};
}
inline double discharge(const State& y) {
    const auto t = temperatures(y);
    const double pa = y[0] * R * t[0] / volume, pb = y[1] * R * t[1] / volume;
    const double critical = std::pow(2. / (gamma + 1.), gamma / (gamma - 1.));
    if (!(pb / pa < critical))
        throw std::runtime_error("Coupled reference left choked-flow domain");
    return .7 * aperture * pa *
           std::sqrt(gamma / (R * t[0]) * std::pow(2. / (gamma + 1.), (gamma + 1.) / (gamma - 1.)));
}
inline State rhs(const State& y, bool heat, bool flow) {
    State d{};
    const auto t = temperatures(y);
    if (heat) {
        const double q0 = film0 * (t[0] - t[2]), q1 = film1 * (t[1] - t[3]);
        const double qs = solid_g * (t[2] - t[3]);
        d[2] -= q0;
        d[3] -= q1;
        d[4] += q0 - qs;
        d[5] += q1 + qs;
    }
    if (flow) {
        const double q = discharge(y), enthalpy = q * cp * t[0];
        d[0] -= q;
        d[1] += q;
        d[2] -= enthalpy;
        d[3] += enthalpy;
    }
    return d;
}
inline State add(State y, const State& d, double h) {
    for (int i = 0; i < 6; ++i)
        y[i] += h * d[i];
    return y;
}
// Exact finite-reservoir adiabatic blowdown, valid while the outlet is choked.
inline State flow_exact(double t) {
    auto y = initial();
    const double x = std::pow(1. + (gamma - 1.) * discharge(y) * t / (2. * y[0]), -2. / (gamma - 1.));
    const double dm = y[0] * (1. - x), du = y[2] * (1. - std::pow(x, gamma));
    y[0] -= dm;
    y[1] += dm;
    y[2] -= du;
    y[3] += du;
    (void)discharge(y);
    return y;
}
// Exact linear heat-network solution exp(A*t)*U, evaluated as a convergent
// matrix-exponential series. Fixed masses: NOT a time-stepping ODE solver.
inline State heat_exact(double t) {
    const auto base = initial();
    auto answer = base, term = base;
    for (int n = 1; n <= 100; ++n) {
        term[0] = base[0];
        term[1] = base[1]; // capacities stay fixed in A
        const auto d = rhs(term, true, false);
        double largest = 0.;
        for (int i = 2; i < 6; ++i) {
            term[i] = d[i] * t / n;
            answer[i] += term[i];
            largest = std::max(largest, std::abs(term[i]));
        }
        if (largest < 1e-15)
            return answer;
    }
    throw std::runtime_error("Heat matrix exponential did not converge");
}
// Simultaneous nonlinear mass + heat equations. This reference is numerical,
// not called an analytical solution. Independently refine it before comparison.
inline State simultaneous(double t, int steps) {
    auto y = initial();
    const double h = t / steps;
    for (int n = 0; n < steps; ++n) {
        const auto a = rhs(y, true, true), b = rhs(add(y, a, h / 2), true, true),
                   c = rhs(add(y, b, h / 2), true, true), d = rhs(add(y, c, h), true, true);
        for (int i = 0; i < 6; ++i)
            y[i] += h * (a[i] + 2 * b[i] + 2 * c[i] + d[i]) / 6;
    }
    return y;
}
} // namespace coupled_reference
