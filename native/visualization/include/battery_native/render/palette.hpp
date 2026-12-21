#pragma once

#include <algorithm>
#include <array>
#include <cmath>

namespace battery {

enum class FieldLayer { Temperature, Degradation };
using Rgb = std::array<float, 3>;

// Neutral charcoal-violet remains distinct from the metallic-grey -> amber -> crimson temperature scale.
inline constexpr Rgb destroyed_rgb{.28f, .10f, .24f};
struct PaletteStop {
    float position;
    Rgb color;
};
// Onsager / Tungar mockup thermal scale: metallic zinc-grey (#909099 -> #a1a1aa) at ambient,
// rising through warm amber (#f59e0b) to Onsager crimson (#e63946 -> #ff4d5a) at runaway.
inline constexpr std::array<PaletteStop, 6> temperature_stops = {{
    {0.00f, {.565f, .565f, .600f}},
    {0.18f, {.631f, .631f, .667f}},
    {0.38f, {.831f, .635f, .341f}},
    {0.58f, {.961f, .620f, .043f}},
    {0.80f, {.902f, .224f, .275f}},
    {1.00f, {1.00f, .302f, .353f}},
}};
inline constexpr auto thermal_lut = [] {
    std::array<Rgb, 256> result{};
    for (int i = 0; i < 256; ++i) {
        const float t = i / 255.f;
        std::size_t k = 1;
        while (k < temperature_stops.size() - 1 && t > temperature_stops[k].position)
            ++k;
        const auto a = temperature_stops[k - 1], b = temperature_stops[k];
        const float w = (t - a.position) / (b.position - a.position);
        for (int j = 0; j < 3; ++j)
            result[i][j] = a.color[j] + w * (b.color[j] - a.color[j]);
    }
    return result;
}();

inline Rgb mix_rgb(const Rgb& a, const Rgb& b, float t) {
    return {a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t};
}

inline float palette_position(float value) {
    return std::isnan(value) ? 0.0f : std::clamp(value, 0.0f, 1.0f);
}

inline Rgb temperature_rgb(float normalized) {
    const float position = palette_position(normalized) * (thermal_lut.size() - 1);
    const auto lower = static_cast<std::size_t>(position);
    const auto upper = std::min(lower + 1, thermal_lut.size() - 1);
    return mix_rgb(thermal_lut[lower], thermal_lut[upper], position - lower);
}

inline constexpr std::array<PaletteStop, 5> degradation_stops = {{
    {0.00f, {0.54f, 0.55f, 0.58f}},
    {0.35f, {0.63f, 0.63f, 0.67f}},
    {0.60f, {0.83f, 0.64f, 0.34f}},
    {0.82f, {0.90f, 0.28f, 0.26f}},
    {1.00f, {0.90f, 0.14f, 0.20f}},
}};
inline Rgb degradation_rgb(float normalized) {
    const auto& stops = degradation_stops;
    const float value = palette_position(normalized);
    std::size_t upper = 1;
    while (upper < stops.size() - 1 && value > stops[upper].position)
        ++upper;
    const auto& low = stops[upper - 1];
    const auto& high = stops[upper];
    return mix_rgb(low.color, high.color, (value - low.position) / (high.position - low.position));
}

// A hot destroyed element retains its true temperature in the thermal layer.
// Its reserved state color is used on the outline, or as fill in degradation.
inline Rgb field_rgb(FieldLayer layer, float normalized, bool destroyed = false) {
    if (layer == FieldLayer::Temperature)
        return temperature_rgb(normalized);
    return destroyed ? destroyed_rgb : degradation_rgb(normalized);
}

} // namespace battery
