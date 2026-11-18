#pragma once
#include "battery_native/simulation/state.hpp"
#include <nlohmann/json.hpp>
#include <cmath>
#include <cstring>
#include <span>

namespace battery {
// Display gas fields, not restart state. Fixed float32 arrays avoid the CBOR
// double/type overhead for thousands of compartments and channels. Global
// conservation ledgers and battery/charge diagnostics use the lossless codec.
template<std::size_t N,class T,class Encode>
nlohmann::json pack_visual_gas(const std::vector<T>& states,Encode encode) {
    std::vector<std::uint8_t> bytes(states.size()*N*sizeof(float));
    for(std::size_t i=0;i<states.size();++i) {
        const std::array<float,N> row=encode(states[i]);
        for(float value:row)if(!std::isfinite(value))throw std::runtime_error("Invalid compact gas field");
        // Field-major layout groups similar magnitudes/zeros for zlib.
        for(std::size_t k=0;k<N;++k)
            std::memcpy(bytes.data()+(k*states.size()+i)*sizeof(float),&row[k],sizeof(float));
    }
    return nlohmann::json::binary(std::move(bytes));
}
template<std::size_t N,class T,class Decode>
std::vector<T> unpack_visual_gas(const nlohmann::json& json,Decode decode) {
    const auto& bytes=json.get_binary();
    if(bytes.size()%(N*sizeof(float)))throw std::runtime_error("Invalid compact gas extent");
    std::vector<T> out(bytes.size()/(N*sizeof(float)));
    for(std::size_t i=0;i<out.size();++i) {
        std::array<float,N> row;
        for(std::size_t k=0;k<N;++k)
            std::memcpy(&row[k],bytes.data()+(k*out.size()+i)*sizeof(float),sizeof(float));
        for(float value:row)if(!std::isfinite(value))throw std::runtime_error("Invalid compact gas value");
        decode(out[i],row);
    }
    return out;
}
#define GAS_FIELDS(X) X(mass_kg) X(energy_j) X(chemical_j) X(temperature_k) X(pressure_pa) \
 X(oxidizer_kg) X(consumed_oxidizer_kg) X(released_energy_j) X(free_volume_m3) X(vapor_kg) X(latent_j) \
 X(ambient_mass_out_kg) X(ambient_energy_out_j) X(ambient_chemical_out_j) X(ambient_oxidizer_out_kg) \
 X(ambient_gross_in_kg) X(ambient_gross_out_kg) X(ambient_entropy_j_k)
#define CHANNEL_FIELDS(X) X(opened_s) X(mass_flow_kg_s) X(proposed_mass_flow_kg_s) X(transferred_kg) \
 X(transferred_energy_j) X(transferred_chemical_j) X(transferred_oxidizer_kg) X(surface_energy_j) \
 X(fracture_work_j) X(opening_fraction) X(effective_area_m2) X(max_bulk_damage) X(max_seam_damage) \
 X(max_thermal_damage) X(aperture_radius_m) X(mixed_mass_kg) X(transferred_vapor_kg) X(transferred_latent_j)
#define WRITE_GAS_FIELD(name) row[k++]=float(state.name);
#define READ_GAS_FIELD(name) state.name=row[k++];
inline nlohmann::json pack_gas(const std::vector<GasState>& states) {
    return pack_visual_gas<18>(states,[](const GasState& state){
        std::array<float,18> row{};std::size_t k=0;GAS_FIELDS(WRITE_GAS_FIELD)
        row[3]=float(std::round(state.temperature_k*4.)/4.);return row;
    });
}
inline std::vector<GasState> unpack_gas(const nlohmann::json& json) {
    return unpack_visual_gas<18,GasState>(json,[](GasState& state,const auto& row){std::size_t k=0;GAS_FIELDS(READ_GAS_FIELD)});
}
inline nlohmann::json pack_channels(const std::vector<GasChannelState>& states) {
    return pack_visual_gas<23>(states,[](const GasChannelState& state){
        std::array<float,23> row{};row[0]=state.open;std::size_t k=1;CHANNEL_FIELDS(WRITE_GAS_FIELD)
        for(double strip:state.aperture_strips_m)row[k++]=float(strip);return row;
    });
}
inline std::vector<GasChannelState> unpack_channels(const nlohmann::json& json) {
    return unpack_visual_gas<23,GasChannelState>(json,[](GasChannelState& state,const auto& row){
        if(row[0]!=0&&row[0]!=1)throw std::runtime_error("Invalid compact channel flag");
        state.open=row[0]!=0;std::size_t k=1;CHANNEL_FIELDS(READ_GAS_FIELD)
        for(auto& strip:state.aperture_strips_m)strip=row[k++];
    });
}
#undef READ_GAS_FIELD
#undef WRITE_GAS_FIELD
#undef CHANNEL_FIELDS
#undef GAS_FIELDS
} // namespace battery
