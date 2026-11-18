#pragma once
#include <cmath>
#include <climits>
#ifdef __CUDACC__
#define SWEEP_HD __host__ __device__
#else
#define SWEEP_HD
#endif
namespace battery::gas_sampling {
// Scheduling estimate at the preferred (un-enlarged) parcel support, not a
// pressure cutoff or physical rate limiter. Using the already saturated,
// enlarged support would stop refining after just a few very noisy visits.
// Actual visits still report residual saturation; the cap is not a guarantee.
SWEEP_HD inline unsigned requested_sweeps(double attempt_rate, double dt) {
    const double exposure = attempt_rate * dt;
    if (!(exposure > 1. + 1e-12)) return 1;
    if (!std::isfinite(exposure) || exposure >= double(UINT_MAX)) return UINT_MAX;
    return static_cast<unsigned>(ceil(exposure));
}
}
#undef SWEEP_HD
