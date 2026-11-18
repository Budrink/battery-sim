#pragma once
#include <cmath>

#ifdef __CUDACC__
#define KINETIC_HD __host__ __device__
#else
#define KINETIC_HD
#endif

// Kinetic angular closure, not a replacement for the hydraulic channel law.
// Momentum has a sign; the symmetric second moment alone cannot encode it.
namespace battery::gas_kinetic {
struct Vector {
    double x = 0., y = 0., z = 0.;
};
KINETIC_HD inline Vector add(Vector a, Vector b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
KINETIC_HD inline Vector scale(Vector a, double b) {
    return {a.x * b, a.y * b, a.z * b};
}
KINETIC_HD inline double dot(Vector a, Vector b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
struct Covariance {
    double xx = 0., yy = 0., zz = 0., xy = 0., xz = 0., yz = 0.;
};
KINETIC_HD inline Covariance isotropic(double variance) {
    return {variance, variance, variance, 0., 0., 0.};
}
KINETIC_HD inline double project(Covariance c, Vector n) {
    return c.xx * n.x * n.x + c.yy * n.y * n.y + c.zz * n.z * n.z +
           2. * (c.xy * n.x * n.y + c.xz * n.x * n.z + c.yz * n.y * n.z);
}
KINETIC_HD inline Covariance momentum_flux(double density, Vector u, Covariance c) {
    return {density * (u.x * u.x + c.xx), density * (u.y * u.y + c.yy), density * (u.z * u.z + c.zz),
            density * (u.x * u.y + c.xy), density * (u.x * u.z + c.xz), density * (u.y * u.z + c.yz)};
}
// E[max(v.n,0)] for a Gaussian velocity distribution. erfc avoids subtracting
// nearly equal CDFs. The negative tail uses the Mills expansion to avoid
// catastrophic cancellation of sigma*phi(z) + mu*Phi(z).
KINETIC_HD inline double positive_speed(double mu, double variance) {
    if (!(variance > 0.))
        return fmax(0., mu);
    const double sigma = sqrt(variance), z = mu / sigma;
    const double phi = exp(-.5 * z * z) * 0.39894228040143267794;
    if (z < -12.) {
        const double inv = 1. / (z * z);
        double sum = inv, term = inv;
        for (int j = 1; j < 12; ++j) {
            term *= -(2 * j + 1) * inv;
            sum += term;
        }
        return sigma * phi * fmax(0., sum);
    }
    return fmax(0., sigma * phi + .5 * mu * erfc(-z * 0.70710678118654752440));
}
// Multiplier of an existing directed hydraulic intensity. No normalization
// over the remaining OPEN edges: blocking one path must not boost the rest.
KINETIC_HD inline double angular_factor(Vector u, Covariance c, Vector n) {
    const double variance = project(c, n);
    if (!(variance > 0.))
        return 0.; // invalid thermal state is rejected by caller
    return positive_speed(dot(u, n), variance) / sqrt(variance / (2. * 3.14159265358979323846));
}
struct Direction {
    int dx = 0, dy = 0, dz = 0;
    Vector unit;
    double distance = 0., weight = 0.;
};
// Full plasma-style 3x3x3 neighborhood, excluding the center. Weights are the
// 26-point degree-7 Lebedev angular quadrature, NOT 26 full physical face areas.
// A caller must still establish an unobstructed route and its hydraulic scale.
KINETIC_HD inline Direction direction(int index) {
    const int code = index < 13 ? index : index + 1;
    const int x = code / 9 - 1, y = code % 9 / 3 - 1, z = code % 3 - 1;
    const int count = x * x + y * y + z * z;
    const double length = sqrt(double(count));
    return {x,      y,
            z,      {x / length, y / length, z / length},
            length, count == 1 ? 1. / 21. : count == 2 ? 4. / 105. : 9. / 280.};
}
struct Reflection {
    Vector velocity, wall_impulse;
    double heat_to_wall = 0.;
};
// Stationary smooth-wall closure. n points from gas INTO the solid; f is the
// fraction of coherent NORMAL kinetic energy thermalized in that solid.
// Thermal accommodation already handled by the heat operator is NOT repeated.
KINETIC_HD inline Reflection reflect(double mass, Vector u, Vector n, double f) {
    const double normal = dot(u, n);
    if (!(mass > 0. && normal > 0.))
        return {u, {}, 0.};
    f = fmin(1., fmax(0., f));
    const double restitution = sqrt(1. - f);
    const Vector impulse = scale(n, mass * (1. + restitution) * normal);
    return {add(u, scale(n, -(1. + restitution) * normal)), impulse, .5 * mass * f * normal * normal};
}
// Rate of coherent stream impacts, independent of the numerical timestep.
KINETIC_HD inline double impact_rate(Vector u, Vector n, double area, double volume) {
    return area > 0. && volume > 0. ? area / volume * fmax(0., dot(u, n)) : 0.;
}
KINETIC_HD inline double event_probability(double rate, double dt) {
    return -expm1(-fmax(0., rate) * fmax(0., dt));
}
// Diagnostic loss law with an explicit mean, not a measured wall property.
// mean=1/2 yields Uniform[0,1]; endpoints are exactly elastic / normal stopping.
KINETIC_HD inline double sampled_loss(double mean, double uniform) {
    if (!(mean > 0.))
        return 0.;
    if (mean >= 1.)
        return 1.;
    return -expm1(log1p(-uniform) * mean / (1. - mean));
}
struct EventClock {
    double hazard = 0.;
    unsigned long long events = 0;
    bool initialized = false;
};
// Returns waiting time if an event fits; otherwise consumes exactly the
// integrated intensity and returns -1. A caller draws the next hazard ONLY
// after an event, never at numerical step boundaries or rejected transfers.
KINETIC_HD inline double consume_clock(EventClock& clock, double rate, double dt) {
    if (!(rate > 0.) || !(dt > 0.))
        return -1.;
    const double wait = clock.hazard / rate;
    if (wait > dt) {
        clock.hazard = fmax(0., clock.hazard - rate * dt);
        return -1.;
    }
    clock.hazard = 0.;
    ++clock.events;
    return wait;
}
struct Parcel {
    double mass = 0.;
    Vector momentum;
    double internal_energy = 0.;
};
KINETIC_HD inline double kinetic_energy(const Parcel& p) {
    return p.mass > 0. ? dot(p.momentum, p.momentum) / (2. * p.mass) : 0.;
}
// In-place conservative boundary event. Wall momentum is a diagnostic of the
// support impulse; no work is assigned to a stationary support.
KINETIC_HD inline Reflection wall_event(Parcel& p, Vector normal, double loss) {
    const auto r = reflect(p.mass, p.mass > 0. ? scale(p.momentum, 1. / p.mass) : Vector{}, normal, loss);
    p.momentum = scale(r.velocity, p.mass);
    return r;
}
} // namespace battery::gas_kinetic
#undef KINETIC_HD
