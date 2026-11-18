#pragma once
#include "battery_native/gas/transport/kinetic_connectivity.hpp"
#include "battery_native/gas/transport/kawasaki_gas_math.hpp"

#ifdef __CUDACC__
#define BOUNDARY_HD __host__ __device__
#else
#define BOUNDARY_HD
#endif
namespace battery::gas_kinetic {
struct Surface {
    Vector inward_normal;        // unit normal from gas INTO solid
    double blocked_area_m2 = 0.; // opened fraction excluded by caller
    double loss_mean = 0.;       // explicit diagnostic material assumption
};
struct SurfaceLedger {
    double heat_j = 0.;
    Vector impulse;
};
// Persistent clock and coherent parcel are caller-owned transactional state.
// Every surface ledger has the same exclusive owner during this operator;
// the caller must gather surface contributions, never race/atomically mutate
// a shared finite-temperature wall while other parcels read it.
// No thermal accommodation: the ordinary connectivity heat operator owns it.
BOUNDARY_HD inline bool advance_boundary(Parcel& parcel, EventClock& clock, const Surface* surfaces,
                                         int count, SurfaceLedger* ledger, double volume, double duration,
                                         unsigned long long seed, unsigned id) {
    if (!(std::isfinite(volume) && volume > 0. && std::isfinite(duration) && duration >= 0. &&
          std::isfinite(parcel.mass) && parcel.mass > 0. && std::isfinite(parcel.internal_energy) &&
          parcel.internal_energy >= 0. && std::isfinite(dot(parcel.momentum, parcel.momentum))) ||
        count < 0)
        return false;
    for (int w = 0; w < count; ++w)
        if (!(std::isfinite(surfaces[w].blocked_area_m2) && surfaces[w].blocked_area_m2 >= 0. &&
              std::isfinite(surfaces[w].loss_mean) && surfaces[w].loss_mean >= 0. &&
              surfaces[w].loss_mean <= 1. &&
              fabs(dot(surfaces[w].inward_normal, surfaces[w].inward_normal) - 1.) < 1e-10))
            return false;
    if (clock.initialized && !(std::isfinite(clock.hazard) && clock.hazard >= 0.))
        return false;
    if (!clock.initialized) {
        clock.hazard = -log(kawasaki::uniform(kawasaki::mix(seed), id, clock.events, 0));
        clock.initialized = true;
    }
    double remaining = duration;
    for (unsigned attempts = 0; remaining > 0.; ++attempts) {
        if (attempts >= 200000)
            return false; // explicit failure, no time truncation
        const auto velocity = parcel.mass > 0. ? scale(parcel.momentum, 1. / parcel.mass) : Vector{};
        double rate = 0.;
        for (int w = 0; w < count; ++w)
            rate += impact_rate(velocity, surfaces[w].inward_normal, surfaces[w].blocked_area_m2, volume);
        const auto serial = clock.events;
        const double wait = consume_clock(clock, rate, remaining);
        if (wait < 0.)
            return true;
        remaining -= wait;
        double pick = kawasaki::uniform(kawasaki::mix(seed), id, serial, 1) * rate;
        int wall = -1;
        for (int w = 0; w < count; ++w) {
            const double r =
                impact_rate(velocity, surfaces[w].inward_normal, surfaces[w].blocked_area_m2, volume);
            if (r > 0.)
                wall = w; // finite-sum roundoff fallback, never select a closed direction
            if (r > 0. && (pick -= r) <= 0.)
                break;
        }
        if (wall < 0)
            return false;
        const auto reflected = wall_event(
            parcel, surfaces[wall].inward_normal,
            sampled_loss(surfaces[wall].loss_mean, kawasaki::uniform(kawasaki::mix(seed), id, serial, 2)));
        ledger[wall].heat_j += reflected.heat_to_wall;
        ledger[wall].impulse = add(ledger[wall].impulse, reflected.wall_impulse);
        clock.hazard = -log(kawasaki::uniform(kawasaki::mix(seed), id, clock.events, 0));
    }
    return true;
}
} // namespace battery::gas_kinetic
#undef BOUNDARY_HD
