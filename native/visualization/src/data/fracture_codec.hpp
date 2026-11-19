#pragma once
#include "battery_native/simulation/state.hpp"
#include <nlohmann/json.hpp>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <stdexcept>

namespace battery {
// Independent sparse keyframes: integer mesh addresses and FP64 opening are
// lossless. Omitted pixels are closed. Column ordering compresses repeated IDs
// and fully open pixels without coupling random seeks to earlier frames.
inline nlohmann::json pack_fractures(const std::vector<FracturePixelObservation>& pixels) {
    std::size_t count=0;
    for(const auto& p:pixels) {
        if(p.object<0 || p.local<0 || !std::isfinite(p.opening_fraction) ||
           p.opening_fraction<0 || p.opening_fraction>1)
            throw std::runtime_error("Invalid recorded fracture pixel");
        count+=p.opening_fraction>0;
    }
    std::vector<std::uint8_t> bytes(count*16);
    std::size_t i=0;
    for(const auto& p:pixels)if(p.opening_fraction>0) {
        const std::int32_t object=p.object,local=p.local;
        std::memcpy(bytes.data()+i*4,&object,4);
        std::memcpy(bytes.data()+count*4+i*4,&local,4);
        std::memcpy(bytes.data()+count*8+i*8,&p.opening_fraction,8);
        ++i;
    }
    return nlohmann::json::binary(std::move(bytes));
}
inline std::vector<FracturePixelObservation> unpack_fractures(const nlohmann::json& packed) {
    const auto& bytes=packed.get_binary();
    if(bytes.size()%16)throw std::runtime_error("Invalid fracture pixel payload extent");
    const auto count=bytes.size()/16;
    std::vector<FracturePixelObservation> pixels(count);
    for(std::size_t i=0;i<count;++i) {
        std::int32_t object,local;
        auto& p=pixels[i];
        std::memcpy(&object,bytes.data()+i*4,4);
        std::memcpy(&local,bytes.data()+count*4+i*4,4);
        std::memcpy(&p.opening_fraction,bytes.data()+count*8+i*8,8);
        p.object=object;p.local=local;
        if(object<0 || local<0 || !std::isfinite(p.opening_fraction) ||
           p.opening_fraction<=0 || p.opening_fraction>1)
            throw std::runtime_error("Invalid compact fracture pixel");
    }
    return pixels;
}
} // namespace battery
