#pragma once

// Layer 3 (Discretization & Topology — Internal Builder Interface):
// Shared geometric helpers and stage entry points for build_thermal_mesh().

#include "battery_native/geometry/control_volume_geometry.hpp"
#include "battery_native/thermal/state_geometry.hpp"
#include "battery_native/thermal/thermal_mesh.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace battery::thermal_detail {

using V = std::array<double, 3>;
using PortMap = std::unordered_map<std::string, const PortConfig*>;

struct Patch {
    int volume = 0;
    int axis = 0;
    double lo[3]{};
    double hi[3]{};
    double area = 0.;
    double half_resistance = 0.;
    const geometry::Face* physical_face = nullptr;
};

inline V xyz(Vec3 p) {
    return {p.x, p.y, p.z};
}

inline void positive(double x, const std::string& what) {
    if (!std::isfinite(x) || x <= 0)
        throw std::runtime_error("Expected positive " + what);
}

inline double maximum_g(const ConnectivityLaw& l) {
    if (l.radiation_coefficient_w_per_k4 > 0.)
        return 4. * l.radiation_coefficient_w_per_k4 * std::pow(l.radiation_temperature_limit_k, 3);
    return std::max(l.background_conductance_w_per_k + l.active_conductance_w_per_k,
                    l.destroyed_background_conductance_w_per_k + l.destroyed_active_conductance_w_per_k) *
           std::max(1.0, l.damage_conductance_factor_at_one);
}

inline void add_link(ThermalMesh& mesh, ThermalLink link) {
    link.maximum_g = maximum_g(link.law) * link.weight;
    mesh.links.push_back(link);
}

inline ThermalLink reference_link(int a, int b, double g) {
    ThermalLink e;
    e.a = a;
    e.b = b;
    e.law = reference_directed_connectivity(g);
    e.initial.conductance_w_per_k = g;
    return e;
}

inline bool is_enclosed(const Scenario& s, std::size_t cell_index) {
    return std::any_of(s.cells.begin(), s.cells.end(),
                       [&](const auto& c) { return c.shell_contents_id == s.cells[cell_index].id; });
}

// Geometry & port projection helpers (mesh_geometry.cpp)
V rotate(const CellConfig& c, V v, bool inverse = false);
V local_point(const CellConfig& c, Vec3 p);
std::vector<Patch> face_patches(const Scenario& s, const ThermalMesh& m, const PortConfig& p);
void validate_material_barrier(const Scenario& s, const ThermalMesh& m, const GasChannel& ch,
                               const PortConfig& outward, const PortMap& ports);

// Stage 1: solid control volumes & internal conduction links (mesh_solids.cpp)
void build_solid_volumes_and_links(const Scenario& s, ThermalMesh& m);

// Stage 2: gas continuum validation, thermal patches & outlets (mesh_gas_validation.cpp)
void validate_and_bind_gas_domain(const Scenario& s, ThermalMesh& m, const PortMap& ports);

// Stage 3: inter-object interfaces & ambient boundaries (mesh_interfaces_boundaries.cpp)
void build_interfaces_and_boundaries(const Scenario& s, ThermalMesh& m, const PortMap& ports);

} // namespace battery::thermal_detail
