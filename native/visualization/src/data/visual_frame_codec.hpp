#pragma once
#include "battery_native/data/visual_frame.hpp"
#include <nlohmann/json.hpp>
#include <bit>
#include <cstring>
#include <cmath>
#include <zlib.h>
#include "compact_gas_codec.hpp"
#include "fracture_codec.hpp"
namespace battery {
// BATTVIEW3 field order is explicit and versioned, independent of C++ layout.
// Arrays avoid allocating a string-key map for every one of thousands of gas
// channels per observation. Names are stored once in the manifest for audit.
#define BATTERY_RECORD_WRITE(field) values.emplace_back(state.field);
#define BATTERY_RECORD_READ(field) archive.at(index++).get_to(state.field);
#define BATTERY_RECORD_NAME(field) names.emplace_back(#field);
#define BATTERY_RECORD_FIELDS(Type, ...) \
    inline void to_json(nlohmann::json& archive, const Type& state) { \
        archive = nlohmann::json::array(); \
        auto& values = archive.get_ref<nlohmann::json::array_t&>(); values.reserve(32); \
        NLOHMANN_JSON_EXPAND(NLOHMANN_JSON_PASTE(BATTERY_RECORD_WRITE, __VA_ARGS__)) \
    } \
    inline void from_json(const nlohmann::json& archive, Type& state) { \
        std::size_t index = 0; \
        NLOHMANN_JSON_EXPAND(NLOHMANN_JSON_PASTE(BATTERY_RECORD_READ, __VA_ARGS__)) \
        if (index != archive.size()) throw std::runtime_error("Unsupported recorded " #Type " layout"); \
    } \
    inline nlohmann::json layout_##Type() { \
        auto names = nlohmann::json::array(); \
        NLOHMANN_JSON_EXPAND(NLOHMANN_JSON_PASTE(BATTERY_RECORD_NAME, __VA_ARGS__)) \
        return names; \
    }

BATTERY_RECORD_FIELDS(CellState, temperature_k, damage, mode, runaway_started_s,
    released_energy_j, joule_energy_j, min_temperature_k, max_temperature_k, max_damage,
    spent_fraction, runaway_fraction, stored_energy_j, boundary_energy_out_j, heat_capacity_j_per_k,
    chemical_energy_remaining_j, ejected_chemical_energy_j, vent_heat_out_j, chemical_power_w, quenched_fraction)
BATTERY_RECORD_FIELDS(InterfaceState, l0_m, l_m, damage, phase, conductance_w_per_k, destroyed_fraction)
BATTERY_RECORD_FIELDS(GasState, mass_kg, energy_j, chemical_j, temperature_k, pressure_pa,
    oxidizer_kg, consumed_oxidizer_kg, released_energy_j, free_volume_m3, vapor_kg, latent_j,
    ambient_mass_out_kg, ambient_energy_out_j, ambient_chemical_out_j, ambient_oxidizer_out_kg,
    ambient_gross_in_kg, ambient_gross_out_kg, ambient_entropy_j_k)
BATTERY_RECORD_FIELDS(GasChannelState, open, opened_s, mass_flow_kg_s, proposed_mass_flow_kg_s,
    transferred_kg, transferred_energy_j, transferred_chemical_j, transferred_oxidizer_kg, surface_energy_j,
    fracture_work_j, opening_fraction, effective_area_m2, max_bulk_damage, max_seam_damage,
    max_thermal_damage, aperture_radius_m, mixed_mass_kg, transferred_vapor_kg, transferred_latent_j, aperture_strips_m)
BATTERY_RECORD_FIELDS(FracturePixelObservation, object, local, opening_fraction)
BATTERY_RECORD_FIELDS(ProcessDiagnostics, gas, channels, fracture_pixels, mass_residual_kg,
    thermal_residual_j, chemical_residual_j, escaped_mass_kg, escaped_energy_j, escaped_chemical_j,
    oxidizer_residual_kg, escaped_oxidizer_kg, fracture_work_j, gas_kinetic_j, joule_energy_j, electrical_chemical_input_j)
BATTERY_RECORD_FIELDS(HeatingProtocolState, previous_time_s, previous_temperature_k,
    commanded_power_w, cutoff_time_s, stopped)
#undef BATTERY_RECORD_FIELDS
#undef BATTERY_RECORD_NAME
#undef BATTERY_RECORD_READ
#undef BATTERY_RECORD_WRITE
inline nlohmann::json recording_field_layouts() {
    return {{"CellState", layout_CellState()}, {"InterfaceState", layout_InterfaceState()},
        {"GasState", layout_GasState()}, {"GasChannelState", layout_GasChannelState()},
        {"FracturePixelObservation", layout_FracturePixelObservation()},
        {"ProcessDiagnostics", layout_ProcessDiagnostics()}, {"HeatingProtocolState", layout_HeatingProtocolState()}};
}
inline nlohmann::json encode_frame(const VisualFrame& f, bool compact = false) {
    if (f.device_samples || std::endian::native != std::endian::little)
        throw std::runtime_error("Recording requires owned little-endian samples");
    std::vector<std::uint8_t> bytes(f.samples.size() * sizeof(f.samples[0]));
    if (!bytes.empty()) std::memcpy(bytes.data(), f.samples.data(), bytes.size());
    const auto& p=f.process;
    nlohmann::json process = compact ? nlohmann::json::array({pack_gas(p.gas),pack_channels(p.channels),
        pack_fractures(p.fracture_pixels),p.mass_residual_kg,p.thermal_residual_j,p.chemical_residual_j,p.escaped_mass_kg,
        p.escaped_energy_j,p.escaped_chemical_j,p.oxidizer_residual_kg,p.escaped_oxidizer_kg,
        p.fracture_work_j,p.gas_kinetic_j,p.joule_energy_j,p.electrical_chemical_input_j}) : nlohmann::json(p);
    return {{"time_s", f.time_s}, {"temperature_window_s", f.temperature_window_s},
        {"temperature_coverage_s", f.temperature_coverage_s}, {"cells", f.cells},
        {"interfaces", f.interfaces}, {"process", std::move(process)}, {"heaters", f.heaters},
        {"charge_energy_j", f.charge_energy_j},
        {"known_channels", f.known_channels}, {"samples_f32le", nlohmann::json::binary(std::move(bytes))}};
}
inline void validate_recorded_numbers(const nlohmann::json& j) {
    if (j.is_number_float() && !std::isfinite(j.get<double>()))
        throw std::runtime_error("Non-finite recorded diagnostic");
    if (j.is_structured()) for (const auto& item : j) validate_recorded_numbers(item);
}
// Each indexed frame is independently compressed; random seek needs no history.
inline std::vector<std::uint8_t> compress_frame(const std::vector<std::uint8_t>& raw, int level = Z_BEST_SPEED) {
    constexpr std::uint64_t limit = 512 * 1024 * 1024;
    const std::uint64_t size = raw.size();
    if (size > limit) throw std::runtime_error("Recording frame exceeds 512 MiB");
    uLongf compressed = compressBound(raw.size());
    std::vector<std::uint8_t> packet(sizeof(size) + compressed);
    std::memcpy(packet.data(), &size, sizeof(size));
    if (compress2(packet.data() + sizeof(size), &compressed, raw.data(), raw.size(), level) != Z_OK)
        throw std::runtime_error("Cannot compress recording frame");
    packet.resize(sizeof(size) + compressed);
    return packet;
}
inline std::vector<std::uint8_t> decompress_frame(const std::vector<std::uint8_t>& packet) {
    std::uint64_t size = 0;
    if (packet.size() < sizeof(size)) throw std::runtime_error("Truncated compressed frame");
    std::memcpy(&size, packet.data(), sizeof(size));
    if (!size || size > 512*1024*1024) throw std::runtime_error("Invalid uncompressed frame extent");
    std::vector<std::uint8_t> raw(size);
    uLongf output_size = size;
    if (uncompress(raw.data(), &output_size, packet.data() + sizeof(size), packet.size() - sizeof(size)) != Z_OK ||
        output_size != size) throw std::runtime_error("Corrupt compressed recording frame");
    return raw;
}
inline VisualFrame decode_frame(const nlohmann::json& j) {
    validate_recorded_numbers(j);
    VisualFrame f;
    j.at("time_s").get_to(f.time_s);
    j.at("temperature_window_s").get_to(f.temperature_window_s);
    j.at("temperature_coverage_s").get_to(f.temperature_coverage_s);
    j.at("cells").get_to(f.cells); j.at("interfaces").get_to(f.interfaces);
    if (j.at("process").at(0).is_binary()) {
        auto process=j.at("process");
        auto gas=unpack_gas(process.at(0));auto channels=unpack_channels(process.at(1));
        auto pixels = process.at(2).is_binary() ? unpack_fractures(process.at(2))
            : process.at(2).get<std::vector<FracturePixelObservation>>();
        process[0]=nlohmann::json::array();process[1]=nlohmann::json::array();
        process[2]=nlohmann::json::array();
        process.get_to(f.process);f.process.gas=std::move(gas);f.process.channels=std::move(channels);f.process.fracture_pixels=std::move(pixels);
    } else j.at("process").get_to(f.process);
    j.at("heaters").get_to(f.heaters);
    j.at("known_channels").get_to(f.known_channels);
    if (j.contains("charge_energy_j")) {
        j.at("charge_energy_j").get_to(f.charge_energy_j);
        if (!f.charge_energy_j.empty() && f.charge_energy_j.size() != f.cells.size())
            throw std::runtime_error("Invalid recorded charge field size");
        for (double charge : f.charge_energy_j)
            if (charge < 0.) throw std::runtime_error("Negative recorded charge reserve");
    }
    const auto& bytes = j.at("samples_f32le").get_binary();
    if (bytes.size() % sizeof(std::array<float, 4>)) throw std::runtime_error("Invalid sample field size");
    f.samples.resize(bytes.size() / sizeof(std::array<float, 4>));
    if (!bytes.empty()) std::memcpy(f.samples.data(), bytes.data(), bytes.size());
    for (const auto& v : f.samples) for (float x : v)
        if (!std::isfinite(x)) throw std::runtime_error("Invalid recorded field sample");
    return f;
}
} // namespace battery
