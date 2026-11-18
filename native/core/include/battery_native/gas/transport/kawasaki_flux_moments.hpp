#pragma once
#include "directed_kawasaki.hpp"
#include "kawasaki_proposal_energy.hpp"
#include "probability_math.hpp"

#ifdef __CUDACC__
#define KFM_HD __host__ __device__
#else
#define KFM_HD
#endif
namespace battery::kawasaki {
// First accepted MASS moment, not mean acceptance count. Uniform parcel
// x in (0,1): E[dm*accept]/E[dm] = 2 integral x*B(f*m*x) dx.
// Fixed Gauss-Legendre quadrature; no extra random trials or physical substeps.
KFM_HD inline double accepted_mass_weight_reference(const Node& a, const Node& b,
                                          const Settings& settings, double fraction) {
    constexpr double x[] = {.0198550717512319, .1016667612931866,
                            .2372337950418355, .4082826787521751,
                            .5917173212478249, .7627662049581645,
                            .8983332387068134, .9801449282487681};
    constexpr double w[] = {.0506142681451881, .1111905172266872,
                            .1568533229389436, .1813418916891810,
                            .1813418916891810, .1568533229389436,
                            .1111905172266872, .0506142681451881};
    double weight = 0.;
#ifdef __CUDACC__
#pragma unroll 1
#endif
    for (int k = 0; k < 8; ++k) {
        const double dm = a.mass * fraction * x[k];
        const auto ds = parcel_entropy_change(a, b, dm, packet_energy(a, dm, settings), 0., settings);
        weight += 2. * w[k] * x[k] * exp(fmin(0., ds.value / (dm * settings.R)));
    }
    return weight;
}
// Only the probability quadrature uses single precision. Inventories, the
// actual parcel energy, acceptance test and conservation ledgers stay double.
// Work with dimensionless ratios so microgram volumes do not lose precision.
// The adiabatic donor identity log(E'/E)=gamma*log(C'/C) also removes two logs.
struct MassWeightCoefficients {
    float ratio, energy_ratio, capacity_a, capacity_b, cv_r, gamma, constant;
    bool valid, pure_donor, pure_receiver;
};
// Valid for this pair snapshot only: support iterations change the proposed
// fraction, not the nodes. Rebuild after every pair update, never across colors.
KFM_HD inline MassWeightCoefficients mass_weight_coefficients(
    const Node& a, const Node& b, const Settings& settings) {
    const double ca = a.solid_capacity + settings.cv * a.mass;
    const double cb = b.solid_capacity + settings.cv * b.mass;
    const double ratio = a.mass / b.mass, energy_ratio = a.energy / b.energy;
    if (!(ratio > 1e-10 && ratio < 1e10 && energy_ratio > 1e-10 && energy_ratio < 1e10 &&
          ca > 0. && cb > 0.))
        return {};
    const float capacity_a = float(settings.cv * a.mass / ca);
    const float capacity_b = float(settings.cv * a.mass / cb);
    const float cv_r = float(settings.cv / settings.R);
    const float gamma = 1.f + 1.f / cv_r;
    const float constant = float(settings.cv / settings.R * log(temperature(b, settings) / temperature(a, settings)) +
                                 log((b.volume / b.mass) / (a.volume / a.mass)));
    return {float(ratio), float(energy_ratio), capacity_a, capacity_b, cv_r, gamma, constant,
            true, a.solid_capacity == 0., b.solid_capacity == 0.};
}
// The entropy reference term reverses sign exactly when endpoints swap.
// Reuse its two logs and the gas constants; keep the dimensionless ratios
// computed from DOUBLE inventories rather than reciprocating rounded floats.
KFM_HD inline MassWeightCoefficients reverse_mass_weight_coefficients(
    const Node& a, const Node& b, const Settings& settings, const MassWeightCoefficients& forward) {
    if (!forward.valid) return {};
    const double ca = a.solid_capacity + settings.cv * a.mass;
    const double cb = b.solid_capacity + settings.cv * b.mass;
    return {float(b.mass/a.mass),float(b.energy/a.energy),
            float(settings.cv*b.mass/cb),float(settings.cv*b.mass/ca),
            forward.cv_r,forward.gamma,-forward.constant,
            true,forward.pure_receiver,forward.pure_donor};
}
KFM_HD inline float specific_parcel_entropy(float f, const MassWeightCoefficients& c) {
    const float r = f*c.ratio, da = f*c.capacity_a, db = f*c.capacity_b;
    const float donor_log = probability_math::log1p(-da);
    const float q = -probability_math::expm1(c.gamma*donor_log)*c.energy_ratio;
    const float donor = c.pure_donor ? 0.f : (1.f/da-1.f)*donor_log -
        (1.f/f-1.f)*probability_math::log1p(-f);
    const float receiver = c.pure_receiver ?
        (1.f/r+1.f)*(c.cv_r*probability_math::log1p(q)-(c.cv_r+1.f)*probability_math::log1p(r)) :
        c.cv_r*(1.f/db+1.f)*(probability_math::log1p(q)-probability_math::log1p(db)) -
        (1.f/r+1.f)*probability_math::log1p(r);
    return c.constant+donor+receiver;
}
template <int Points = 8>
KFM_HD inline double accepted_mass_weight(const Node& a, const Node& b,
                                          const Settings& settings, double fraction,
                                          const MassWeightCoefficients& c) {
    if (!(c.valid && fraction > 1e-10 && fraction <= 1.))
        return accepted_mass_weight_reference(a, b, settings, fraction);
    constexpr float x[] = {.0198550717512319f, .1016667612931866f, .2372337950418355f,
                           .4082826787521751f, .5917173212478249f, .7627662049581645f,
                           .8983332387068134f, .9801449282487681f};
    constexpr float w[] = {.0506142681451881f, .1111905172266872f, .1568533229389436f,
                           .1813418916891810f, .1813418916891810f, .1568533229389436f,
                           .1111905172266872f, .0506142681451881f};
    constexpr float x4[] = {.06943184420297371f, .33000947820757187f,
                           .6699905217924281f, .9305681557970262f};
    constexpr float w4[] = {.17392742256872693f, .32607257743127307f,
                           .32607257743127307f, .17392742256872693f};
    constexpr float x5[] = {.046910077030668f, .230765344947158f, .5f,
                           .769234655052842f, .953089922969332f};
    constexpr float w5[] = {.118463442528095f, .239314335249683f, .284444444444444f,
                           .239314335249683f, .118463442528095f};
    float weight = 0.f;
#ifdef __CUDACC__
#pragma unroll 1
#endif
    for (int k = 0; k < Points; ++k) {
        const float position = Points == 4 ? x4[k] : Points == 5 ? x5[k] : x[k];
        const float weight_k = Points == 4 ? w4[k] : Points == 5 ? w5[k] : w[k];
        const float f = float(fraction) * position;
        const float da = f * c.capacity_a, db = f * c.capacity_b;
        if (!(da > 0.f && db > 0.f))
            return accepted_mass_weight_reference(a, b, settings, fraction);
        // Without immobile material da=f and db=r exactly. Cancel identical
        // donor terms and collect receiver logs BEFORE evaluating them.
        const float entropy = specific_parcel_entropy(f, c);
        weight += 2.f * weight_k * position * probability_math::exp(fminf(0.f, entropy));
    }
    return weight > 0.f && std::isfinite(weight) ? double(weight)
        : accepted_mass_weight_reference(a, b, settings, fraction);
}
KFM_HD inline double accepted_mass_weight(const Node& a, const Node& b,
                                          const Settings& settings, double fraction) {
    return accepted_mass_weight(a, b, settings, fraction, mass_weight_coefficients(a, b, settings));
}
struct CrossingFlux { double ab, ba; };
// Small packets have smooth specific entropy. Keep the 8-point reference for
// large donor depletion/receiver loading; only the mean-flux coefficient uses
// this cheaper quadrature, NEVER the actual Boltzmann acceptance or ledgers.
KFM_HD inline double transport_mass_weight(const Node& a, const Node& b, const Settings& settings,
                                           double fraction, const MassWeightCoefficients& c) {
    if (c.valid && fraction > 1e-10 && (fraction <= .75 ||
        (fraction <= 1. && c.pure_donor && c.pure_receiver && c.gamma >= 1.15f)) && fraction * c.ratio <= 2. &&
        fraction * c.capacity_b <= 2. && fraction * c.capacity_a * c.energy_ratio * c.gamma <= 2.) {
        // Do not integrate across the Boltzmann min(0,dS) kink with a lower
        // order rule. Smooth intervals alone get the cheaper quadrature.
        const float start = c.constant + c.cv_r *
            (c.gamma * c.capacity_a * c.energy_ratio / c.capacity_b - 1.f) - 1.f;
        // The pure-gas donor term cancels analytically, including f=1; avoid
        // evaluating log(0)*0 at that endpoint when checking for a kink.
        const float end = specific_parcel_entropy(float(fmin(fraction, 1.-1e-6)), c);
        if (std::isfinite(start) && std::isfinite(end) && start * end >= 0.f)
            return fraction <= .75 ? accepted_mass_weight<4>(a, b, settings, fraction, c)
                                   : accepted_mass_weight<5>(a, b, settings, fraction, c);
    }
    return accepted_mass_weight(a, b, settings, fraction, c);
}
KFM_HD inline CrossingFlux crossing_flux(double signed_flow, double exchange) {
    // F+ - F- = q; F+*F- = J^2. Stable even for strong directed flow.
    const double large = .5 * hypot(signed_flow, 2. * exchange) + .5 * fabs(signed_flow);
    const double small = large > 0. ? exchange * (exchange / large) : 0.;
    return signed_flow >= 0. ? CrossingFlux{large, small} : CrossingFlux{small, large};
}
KFM_HD inline directed_kawasaki::Connectivity flux_connectivity(
    const Node& a, const Node& b, const Settings& settings, double dt,
    double signed_flow, double thermal_ab, double thermal_ba) {
    using namespace directed_kawasaki;
    auto s = for_interval(normalized(thermal_ab, thermal_ba, settings.packet_fraction,
                                    a.volume, b.volume), dt);
    const auto ab = mass_weight_coefficients(a, b, settings);
    const auto ba = reverse_mass_weight_coefficients(a, b, settings, ab);
    // Determine S from the first accepted moment on THIS proposal support.
    // Never retry a rejected parcel, move a prescribed q*dt, or renormalize
    // the other open edges. If one visit cannot carry the flux, report it.
#ifdef __CUDACC__
#pragma unroll 1
#endif
    for (int pass = 0; pass < 8; ++pass) {
        const double wa = transport_mass_weight(a, b, settings, s.fraction_ab, ab);
        const double wb = transport_mass_weight(b, a, settings, s.fraction_ba, ba);
        // Exponential TILT only: S_ab*S_ba = thermal_ab*thermal_ba.
        // Preserve the original activity (and all Boltzmann rejections), not
        // an artificially increased two-way flux after rejected proposals.
        const double accepted_ab = a.mass * thermal_ab * wa;
        const double accepted_ba = b.mass * thermal_ba * wb;
        const auto flux = crossing_flux(signed_flow, sqrt(accepted_ab) * sqrt(accepted_ba));
        s.ab = flux.ab / (a.mass * wa);
        s.ba = flux.ba / (b.mass * wb);
        s.attempt_rate = 4. * fmax(s.ab / s.fraction_ab, s.ba / s.fraction_ba);
        if (pass == 7) break;
        const auto enlarged = for_interval(s, dt);
        if (enlarged.fraction_ab == s.fraction_ab && enlarged.fraction_ba == s.fraction_ba) break;
        s = enlarged;
    }
    return s;
}
} // namespace battery::kawasaki
#undef KFM_HD
