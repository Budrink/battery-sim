#pragma once
#include <cmath>
#include <cstdint>
#include <string>
#ifdef __CUDACC__
#define BATTERY_RUPTURE_HD __host__ __device__
#else
#define BATTERY_RUPTURE_HD
#endif
namespace battery {
// Stateless, seeded per physical channel identifier and local pixel index.
// Draw once during mesh upload: retries and CUDA tiling never consume a stream.
inline std::uint64_t pixel_channel_key(const std::string& id) {
    std::uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : id) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}
BATTERY_RUPTURE_HD inline std::uint64_t pixel_mix(std::uint64_t z) {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
// Counter-based independent marks: stream 0 is the waiting hazard, stream 1
// is the fragment area. Retries never consume RNG state. Physical fragment
// scale is independent of the numerical surface mesh.
BATTERY_RUPTURE_HD inline double area_event_exponential(std::uint64_t key, std::uint64_t event,
                                                     std::uint64_t stream) {
    const auto bits = pixel_mix(key ^ pixel_mix(event) ^ pixel_mix(stream + 0x41f8d9a3ULL));
    const double u = (double(bits >> 12) + .5) * 0x1p-52;
    return -log(u);
}
} // namespace battery
#undef BATTERY_RUPTURE_HD

