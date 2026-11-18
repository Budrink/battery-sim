#pragma once
#include "battery_native/thermal/thermal_mesh.hpp"
#include <cstdint>

namespace battery {
struct FracturePixel {
    int object = -1, local = -1, channel = -1;
    int neighbors[4]{-1, -1, -1, -1};
    double area = 0., weak_fraction = 0., weak_factor = 1.;
    std::uint64_t key = 0;
};
struct FractureBinding {
    int pixel, thermal, channel;
    double area;
};
struct FractureMesh {
    std::vector<FracturePixel> pixels;
    std::vector<FractureBinding> bindings;
    std::vector<int> groups{0};
};
// Only mechanics is refined. Neither the thermal graph nor the gas graph is
// modified. Bindings partition BOTH the pixel area and the coarse channel area.
FractureMesh build_fracture_mesh(const Scenario&, const ThermalMesh&);
}
