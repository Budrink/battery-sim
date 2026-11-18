#pragma once
#include <cmath>

#ifdef __CUDACC__
#define PROB_HD __host__ __device__
#else
#define PROB_HD
#endif
namespace battery::kawasaki::probability_math {
// Probability quadrature ONLY. Never use these approximations for conserved
// inventories, parcel energy, chemistry or the actual Boltzmann acceptance.
// Near zero, polynomials avoid cancellation in log(1+x) and exp(x)-1.
// At |x| <= 1/8 the truncation bounds are 8.6e-9 and 1e-10 respectively
// (before floating-point rounding).
PROB_HD inline float log1p(float x) {
    if (fabsf(x) <= .125f)
        return x * (1.f + x * (-.5f + x * (1.f / 3.f + x * (-.25f +
               x * (.2f + x * (-1.f / 6.f + x / 7.f))))));
#ifdef __CUDA_ARCH__
    return __logf(1.f + x);
#else
    return log1pf(x);
#endif
}
PROB_HD inline float expm1(float x) {
    if (fabsf(x) <= .125f)
        return x * (1.f + x * (.5f + x * (1.f / 6.f + x * (1.f / 24.f +
               x * (1.f / 120.f + x / 720.f)))));
#ifdef __CUDA_ARCH__
    return __expf(x) - 1.f;
#else
    return expm1f(x);
#endif
}
PROB_HD inline float exp(float x) {
#ifdef __CUDA_ARCH__
    return __expf(x);
#else
    return expf(x);
#endif
}
} // namespace battery::kawasaki::probability_math
#undef PROB_HD
