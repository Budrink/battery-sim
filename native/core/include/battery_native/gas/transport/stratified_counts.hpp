#pragma once
#include <cmath>

#ifdef __CUDACC__
#define SC_HD __host__ __device__
#else
#define SC_HD
#endif

namespace battery::gas_sampling {
// One random shift per source. These are the SAME strata u_k=(k+shift)/N
// used by endpoint sampling, not independent binomial draws. Counting them
// analytically removes the O(N) packet loop without changing the sample law.
// Input CDF must already be finite, monotone and conservative. This helper
// does not repair an invalid transition operator by clipping/renormalizing it.
SC_HD inline int count_below(double cdf, double shift, int packets) {
    if (cdf <= 0.) return 0;
    if (cdf >= 1.) return packets;
    int n = static_cast<int>(ceil(cdf * packets - shift));
    // Correct the last floating point ulp using the original sampler's exact
    // comparison. Important when a CDF boundary equals one of the strata.
    if (n > 0 && (double(n - 1) + shift) / packets >= cdf) --n;
    if (n < packets && (double(n) + shift) / packets < cdf) ++n;
    return n;
}
} // namespace battery::gas_sampling
#undef SC_HD
