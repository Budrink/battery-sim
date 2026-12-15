// Layer 3 (Discretization & Topology): Solid object control-volume generation
// and internal conduction link construction (curved meshes & structured grids).

#include "thermal_mesh_internal.hpp"
#include "battery_native/chemistry/reaction.hpp"
#include "battery_native/thermal/object_grid.hpp"

namespace battery::thermal_detail {

void build_solid_volumes_and_links(const Scenario& s, ThermalMesh& m) {
    m.object_offsets.push_back(0);
    for (std::size_t object = 0; object < s.cells.size(); ++object) {
        const auto& c = s.cells[object];
        if (!c.is_battery && c.runaway_energy_j != 0)
            throw std::runtime_error("Passive material cannot have a runaway energy source: " + c.id);
        if (c.isothermal && c.has_bulk_connectivity)
            throw std::runtime_error("Isothermal constraint conflicts with finite bulk connectivity: " + c.id);
        if (c.isothermal && !c.initial_temperature_field_k.empty() &&
            std::any_of(c.initial_temperature_field_k.begin(), c.initial_temperature_field_k.end(),
                        [&](double t) { return t != c.initial_temperature_field_k.front(); }))
            throw std::runtime_error("Isothermal object requires a uniform initial field: " + c.id);

        if (c.control_volumes) {
            if (c.orientation_xyzw != std::array<double, 4>{0, 0, 0, 1})
                throw std::runtime_error(
                    "Physical control-volume poses currently require identity orientation: " + c.id);
            const auto& geometry = *c.control_volumes;
            auto checked = geometry;
            checked.validate_and_index();
            if (geometry.volumes.size() + m.volumes.size() > 4000000)
                throw std::runtime_error("Thermal mesh exceeds 4M-volume safety limit");
            double total = 0.;
            for (const auto& v : geometry.volumes)
                total += v.measure_m3;
            positive(c.heat_capacity_j_per_k, "object capacity");
            for (double k : c.conductivity_w_per_m_k)
                positive(k, "conductivity");
            if (!c.initial_temperature_field_k.empty() &&
                c.initial_temperature_field_k.size() != geometry.volumes.size())
                throw std::runtime_error("Initial field does not match physical mesh: " + c.id);
            const int base = static_cast<int>(m.volumes.size());
            std::vector<bool> surface(geometry.volumes.size(), false);
            for (const auto& f : geometry.faces)
                if (f.b < 0)
                    surface[f.a] = true;
            for (std::size_t i = 0; i < geometry.volumes.size(); ++i) {
                const auto& v = geometry.volumes[i];
                const double t = c.initial_temperature_field_k.empty() ? c.initial_temperature_k
                                                                       : c.initial_temperature_field_k[i];
                positive(t, "temperature");
                m.volumes.push_back({static_cast<int>(object),
                                     v.center,
                                     {v.bounds_high.x - v.bounds_low.x, v.bounds_high.y - v.bounds_low.y,
                                      v.bounds_high.z - v.bounds_low.z},
                                     c.heat_capacity_j_per_k * v.measure_m3 / total,
                                     t,
                                     surface[i] ? ThermalRegion::Shell : ThermalRegion::Core,
                                     v.measure_m3});
            }
            if (!c.isothermal)
                for (const auto& f : geometry.faces)
                    if (f.b >= 0) {
                        const double g = c.conductivity_w_per_m_k[f.material_axis] * f.area_m2 /
                                         (f.distance_a_m + f.distance_b_m);
                        auto link = reference_link(base + f.a, base + f.b, g);
                        link.geometry_axis = f.material_axis;
                        if (c.has_bulk_connectivity) {
                            link.law = c.bulk_connectivity;
                            link.law.background_conductance_w_per_k *= g;
                            link.law.active_conductance_w_per_k *= g;
                            link.law.destroyed_background_conductance_w_per_k *= g;
                            link.law.destroyed_active_conductance_w_per_k *= g;
                            link.initial.l0_m = link.law.l0_m;
                            link.initial.l_m = link.law.l_low_m;
                        }
                        link.law.endpoint_a = link.law.endpoint_b =
                            c.has_bulk_response ? c.bulk_response : c.surface_connectivity;
                        add_link(m, link);
                        m.links.back().maximum_g *= maximum_reaction_factor(c, f.material_axis);
                        if (c.bulk_failure_transient.relaxation_time_s > 0)
                            m.links.back().maximum_g = std::max(
                                m.links.back().maximum_g, g * c.bulk_failure_transient.peak_factor);
                        if (c.conversion.enabled)
                            m.links.back().maximum_g *=
                                std::max(1., c.conversion.residue_conductivity[f.material_axis]);
                    }
            m.object_offsets.push_back(static_cast<int>(m.volumes.size()));
            continue;
        }

        if (c.shape == ShapeKind::Cylinder)
            throw std::runtime_error(
                "CUDA v1 mesh supports prismatic/pouch volumes; cylinder mesher not implemented: " + c.id);
        if (c.dimensions_m.size() != 3)
            throw std::runtime_error("Missing 3D geometry: " + c.id);
        auto n = c.thermal_divisions;
        std::size_t count = 1;
        for (int k = 0; k < 3; ++k) {
            if (n[k] < 1 || n[k] > 256)
                throw std::runtime_error("thermal_divisions must be in [1,256]");
            count *= n[k];
            positive(c.dimensions_m[k], "dimension");
            positive(c.conductivity_w_per_m_k[k], "conductivity");
        }
        if (count + m.volumes.size() > 4000000)
            throw std::runtime_error("Thermal mesh exceeds 4M-volume safety limit");
        if (!c.initial_temperature_field_k.empty() && c.initial_temperature_field_k.size() != count)
            throw std::runtime_error("Initial field size does not match thermal_divisions: " + c.id);
        const auto grid = object_grid(s, c);
        const double object_volume = c.dimensions_m[0] * c.dimensions_m[1] * c.dimensions_m[2];
        const int base = static_cast<int>(m.volumes.size());
        for (int z = 0; z < n[2]; ++z)
            for (int y = 0; y < n[1]; ++y)
                for (int x = 0; x < n[0]; ++x) {
                    const int local = x + n[0] * (y + n[1] * z);
                    const int pos[3]{x, y, z}, stride[3]{1, n[0], n[0] * n[1]};
                    V h{}, center{};
                    for (int d = 0; d < 3; ++d) {
                        h[d] = grid[d][pos[d] + 1] - grid[d][pos[d]];
                        center[d] = (grid[d][pos[d] + 1] + grid[d][pos[d]]) / 2;
                    }
                    const double t = c.initial_temperature_field_k.empty()
                                         ? c.initial_temperature_k
                                         : c.initial_temperature_field_k[local];
                    positive(t, "initial temperature");
                    m.volumes.push_back({static_cast<int>(object),
                                         {center[0], center[1], center[2]},
                                         {h[0], h[1], h[2]},
                                         c.heat_capacity_j_per_k * (h[0] * h[1] * h[2] / object_volume),
                                         t,
                                         volume_region(x, y, z, n)});
                    // An isothermal object uses an energy-conserving algebraic constraint
                    // on CUDA, not arbitrarily stiff internal diffusion links.
                    for (int k = 0; k < 3; ++k)
                        if (!c.isothermal && pos[k] + 1 < n[k]) {
                            const double area = h[(k + 1) % 3] * h[(k + 2) % 3];
                            const double distance = (grid[k][pos[k] + 2] - grid[k][pos[k]]) / 2;
                            const double base_g = c.conductivity_w_per_m_k[k] * area / distance;
                            auto link = reference_link(base + local, base + local + stride[k], base_g);
                            link.geometry_axis = k;
                            if (c.has_bulk_connectivity) {
                                link.law = c.bulk_connectivity;
                                link.law.background_conductance_w_per_k *= base_g;
                                link.law.active_conductance_w_per_k *= base_g;
                                link.law.destroyed_background_conductance_w_per_k *= base_g;
                                link.law.destroyed_active_conductance_w_per_k *= base_g;
                                link.initial.l0_m = link.law.l0_m;
                                link.initial.l_m = link.law.l_low_m;
                            }
                            link.law.endpoint_a = link.law.endpoint_b =
                                c.has_bulk_response ? c.bulk_response : c.surface_connectivity;
                            add_link(m, link);
                            if (c.bulk_failure_transient.relaxation_time_s > 0)
                                m.links.back().maximum_g = std::max(
                                    m.links.back().maximum_g, base_g * c.bulk_failure_transient.peak_factor);
                            m.links.back().maximum_g *= maximum_reaction_factor(c, k);
                            if (c.conversion.enabled)
                                m.links.back().maximum_g *=
                                    std::max(1., c.conversion.residue_conductivity[k]);
                        }
                }
        m.object_offsets.push_back(static_cast<int>(m.volumes.size()));
    }
}

} // namespace battery::thermal_detail
