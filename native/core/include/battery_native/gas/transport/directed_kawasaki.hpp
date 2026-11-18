#pragma once
#include <cmath>
#ifdef __CUDACC__
#define DKM_HD __host__ __device__
#else
#define DKM_HD
#endif

namespace battery::directed_kawasaki {
// Directed escape intensity, 1/s. These are NOT transferred masses or symmetric
// edge weights. The caller constructs them from the physical aperture, pressure,
// energy and incoming face-velocity memory.
struct Connectivity {
    double ab = 0., ba = 0.;
    double attempt_rate = 0.;
    double fraction_ab = 0., fraction_ba = 0.;
    double support_ab = 0., support_ba = 0.; // common-volume support at alpha=1
};
DKM_HD inline double proposal_fraction(double fraction) {
    return fmin(1., fmax(1e-12, fraction));
}
DKM_HD inline double proposed_mass(double donor_mass, double fraction, double uniform) {
    return donor_mass * proposal_fraction(fraction) * uniform;
}
DKM_HD inline Connectivity normalized(double ab, double ba, double fraction, double volume_a = 1.,
                                      double volume_b = 1.) {
    const double alpha = proposal_fraction(fraction);
    // A parcel samples the common geometric volume of the pair. For equal
    // cells this is alpha*m_donor. A macroscopic reservoir next to a tiny pore
    // must not propose a macroscopic chunk into that pore. No pressure or q*dt
    // enters this geometric proposal support.
    Connectivity s{fmax(0., ab), fmax(0., ba), 0., alpha * fmin(1., volume_b / volume_a),
                   alpha * fmin(1., volume_a / volume_b)};
    s.support_ab = fmin(1., volume_b / volume_a);
    s.support_ba = fmin(1., volume_a / volume_b);
    if (s.ab > 0. || s.ba > 0.)
        s.attempt_rate = 4. * fmax(s.ab / s.fraction_ab, s.ba / s.fraction_ba);
    return s;
}
DKM_HD inline double acceptance(const Connectivity& s, bool forward) {
    // Attempts select either donor with probability 1/2; E[proposal]=alpha*m/2.
    // Therefore nu * (1/2) * P_ik * alpha*m_i/2 = S_ik*m_i.
    // Time belongs to the attempt clock, not to a prescribed packet q*dt.
    const double intensity = forward ? s.ab : s.ba;
    const double fraction = forward ? s.fraction_ab : s.fraction_ba;
    return s.attempt_rate > 0. && intensity > 0. && fraction > 0.
               ? fmin(1., 4. * intensity / (fraction * s.attempt_rate))
               : 0.;
}
// Enlarge the RANDOM proposal support, not a chosen packet, to fit one visit
// into dt. Scale both directions equally: the directed S ratio is unchanged.
// alpha is the preferred noise granularity, not an artificial throughput cap.
DKM_HD inline Connectivity for_interval(Connectivity s, double dt) {
    if (!(s.attempt_rate > 0. && dt > 0.))
        return s;
    const double maximum = fmin(s.support_ab / s.fraction_ab, s.support_ba / s.fraction_ba);
    const double scale = fmin(maximum, fmax(1., s.attempt_rate * dt));
    s.fraction_ab *= scale;
    s.fraction_ba *= scale;
    s.attempt_rate /= scale;
    return s;
}
// Exact first proposal moment for a representable window BEFORE Boltzmann:
// (1/2 donor choice) * (f*m/2 mean parcel) * (nu*dt*P_direction) = S*m*dt.
// A Bernoulli visit is not a Poisson "at least one event" probability: using
// 1-exp(-nu*dt) would lose first moment even after resizing the support.
DKM_HD inline double visit_probability(const Connectivity& s, bool forward, double dt) {
    return fmin(1., s.attempt_rate * fmax(0., dt)) * acceptance(s, forward);
}
// Geometric support exhausted: one visit cannot represent the requested first
// moment. Keep conservative bounds; expose this condition rather than claiming
// time equivalence or silently creating additional pair events.
DKM_HD inline bool time_saturated(const Connectivity& s, double dt) {
    return s.attempt_rate * dt > 1. + 1e-12;
}
// First accepted SIGNED moment represented by one visit. Saturation clips the
// common attempt clock in visit_probability, so it scales both directional
// moments equally. This is an accounting identity, not another flow limiter.
DKM_HD inline double represented_mean_flow(const Connectivity& s, double dt, double physical_flow) {
    if (!(dt > 0. && s.attempt_rate > 0.)) return 0.;
    return physical_flow * fmin(1., 1. / (s.attempt_rate * dt));
}
} // namespace battery::directed_kawasaki
#undef DKM_HD
