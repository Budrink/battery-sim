#pragma once
#include <cmath>
#ifdef __CUDACC__
#define SP_HD __host__ __device__
#else
#define SP_HD
#endif
namespace battery {
// Reduced crack-tip weakening, not an elastic stress solver. A closed neighbour
// has no effect; the largest adjacent opening lowers the local pressure barrier.
SP_HD inline double neighbor_barrier(double largest_opening, double weakening) {
    return 1. - weakening * fmin(1., fmax(0., largest_opening));
}
// A loaded plate is not necessarily a moving plate. At frozen pressure no
// neighbour can weaken until the first event fires. This exact first-event
// lookahead permits one gas pass while clocks are merely accumulating hazard.
// Use the same waiting-time arithmetic as advance_stochastic_plate, no new RNG.
SP_HD inline bool fracture_event_due(double rate, double hazard, double threshold, double dt) {
    return rate > 0. && dt > 0. && fmax(0., threshold - hazard) / rate <= dt;
}
// Random-time-change integration: H_i += integral lambda_i dt; each event uses
// an independent Exp(1) mark. Frozen pressure within the outer step; rates are
// recomputed after every local rupture, so a neighbour can respond in this step.
// No Bernoulli draw per solver step, no limit of one rupture per outer step.
template<class Access> SP_HD void advance_stochastic_plate(Access& a, double dt) {
    int rank = 0;
    while (dt > 0.) {
        int selected = -1;
        double wait = dt;
        for (int i = 0; i < a.size(); ++i) {
            const double rate = a.event_rate(i);
            if (!(rate > 0.) || a.open(i) >= 1.) continue;
            const double remaining = fmax(0., a.threshold(i) - a.hazard(i));
            const double at = remaining / rate;
            if (at <= wait) { wait = at; selected = i; }
        }
        // Advance ALL clocks before changing any opening/rate.
        for (int i = 0; i < a.size(); ++i)
            a.add_hazard(i, a.event_rate(i) * wait);
        dt = fmax(0., dt - wait);
        if (selected < 0) break;
        a.fire(selected, rank++);
        // Every event opens a positive finite fraction or completes a tile:
        // the event count is bounded by sum ceil(1 / fragment_fraction).
    }
}
} // namespace battery
#undef SP_HD
