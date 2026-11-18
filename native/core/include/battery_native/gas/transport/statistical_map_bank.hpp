#pragma once
#include "statistical_maps.hpp"
#include "kawasaki_gas.hpp"

namespace battery::gas_sampling {
// Topology only: opening, pressure, material and temperature MUST NOT enter.
MapBank build_map_bank(const kawasaki::Network&,int partitions,std::uint64_t seed);
void validate_map_bank(const kawasaki::Network&,const MapBank&);
}
