#pragma once
#include <cstdint>

namespace battery {
// Kernel argument resolved at execution, not graph construction. Ordinary
// launches carry a value; a reusable device-driven graph carries a pointer.
// Host conversion is deliberately the launch-time bound, never a device read.
template<class T> struct DeviceValue {
    T value{};
    const T* device = nullptr;
    double scale = 1.;
#ifdef __CUDACC__
    __host__ __device__
#endif
    DeviceValue(T v = {}, const T* p = nullptr, double s = 1.) : value(v), device(p), scale(s) {}
#ifdef __CUDACC__
    __host__ __device__
#endif
    operator T() const {
#ifdef __CUDA_ARCH__
        return device ? (scale == 1. ? *device : T(*device * scale)) : value;
#else
        return value;
#endif
    }
};
using DeviceScalar = DeviceValue<double>;
} // namespace battery
