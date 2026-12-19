#include "contract_internal.hpp"
#include "battery_native/scenario_document.hpp"
#include "battery_native/thermal/object_grid.hpp"
#include "battery_native/contracts/enclosure_medium.hpp"
#include "battery_native/contracts/enclosure_openings.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <set>
#include <vector>

namespace battery::contract_detail {
namespace {
using V = std::array<double, 3>;
constexpr double eps = 1e-10;
struct Box {
    V lo{}, hi{};
};
double volume(const Box& b) {
    return (b.hi[0] - b.lo[0]) * (b.hi[1] - b.lo[1]) * (b.hi[2] - b.lo[2]);
}
V center(const Box& b) {
    return {(b.lo[0] + b.hi[0]) / 2, (b.lo[1] + b.hi[1]) / 2, (b.lo[2] + b.hi[2]) / 2};
}
Box box(const CellConfig& c) {
    if(c.control_volumes || c.shape==ShapeKind::Cylinder)
        fail("gas_mesh", "This rectangular CSG mesher cannot rebuild physical curved solids. Keep the explicit gas graph or use a curved cut-cell mesher; no bounding-box substitution is allowed.");
    Box b;
    const V p{c.position_m.x, c.position_m.y, c.position_m.z};
    for (int d = 0; d < 3; ++d) {
        b.lo[d] = p[d] - c.dimensions_m[d] / 2;
        b.hi[d] = p[d] + c.dimensions_m[d] / 2;
    }
    return b;
}
// Exact axis-aligned CSG. Each subtraction produces disjoint boxes; no gas is
// placed inside a pad, shell or battery, including thin barriers below mesh size.
void subtract(const Box& source, const Box& solid, std::vector<Box>& free) {
    Box intersection;
    for (int d = 0; d < 3; ++d) {
        intersection.lo[d] = std::max(source.lo[d], solid.lo[d]);
        intersection.hi[d] = std::min(source.hi[d], solid.hi[d]);
        if (intersection.hi[d] - intersection.lo[d] <= eps) {
            free.push_back(source);
            return;
        }
    }
    Box rest = source;
    for (int d = 0; d < 3; ++d) {
        if (intersection.lo[d] - rest.lo[d] > eps) {
            auto part = rest;
            part.hi[d] = intersection.lo[d];
            free.push_back(part);
        }
        if (rest.hi[d] - intersection.hi[d] > eps) {
            auto part = rest;
            part.lo[d] = intersection.hi[d];
            free.push_back(part);
        }
        rest.lo[d] = intersection.lo[d];
        rest.hi[d] = intersection.hi[d];
    }
}
// Rectangle of actual shared face, including nonconforming neighbours.
double overlap_face(const Box& a, const Box& b, int axis, double plane, V& middle, V& extent) {
    const int u = (axis + 1) % 3, v = (axis + 2) % 3;
    middle[axis] = plane;
    extent[axis] = 0;
    for (int d : {u, v}) {
        const double lo = std::max(a.lo[d], b.lo[d]), hi = std::min(a.hi[d], b.hi[d]);
        if (hi - lo <= eps)
            return 0;
        middle[d] = (hi + lo) / 2;
        extent[d] = hi - lo;
    }
    return extent[u] * extent[v];
}
J thermal_law(double g) {
    return {{"kind", "directed_geometry"},
            {"background_conductance_w_per_k", .01 * g},
            {"active_conductance_w_per_k", 1.98 * g}};
}
// A contact law per square metre, not a pre-integrated contact from another
// fixture. Only its extensive conductances scale with the exposed face area.
J surface_law(const J& reference, double area) {
    J law = reference;
    for (const auto* key :
         {"background_conductance_w_per_k", "active_conductance_w_per_k",
          "destroyed_background_conductance_w_per_k", "destroyed_active_conductance_w_per_k"})
        if (law.contains(key))
            law[key] = law.at(key).get<double>() * area;
    return law;
}
#include "uniform_gas_grid.hpp"
#include "uniform_gas_stencil.hpp"
void route_outlets(J& net, const Scenario& scene, const std::vector<Box>& grid, const std::string& id,
                   const std::string& seed_id) {
    const auto name = [&](std::size_t i) { return id + "-air-" + std::to_string(i); };
    // Each opening discharges locally, not into a global mixing reservoir.
    // Native shell patches remain the aperture resolution; their centres
    // (or valve centres) select the immediately adjacent free gas volume.
    for (auto& ch : net["channels"]) {
        if (ch.at("from") == seed_id)
            fail("gas_mesh", "Outgoing template channels require explicit spatial placement");
        if (ch.at("to") != seed_id)
            continue;
        if (!ch.contains("port_id"))
            fail("gas_mesh", "Cannot place a channel without a physical port");
        const auto p = std::find_if(scene.ports.begin(), scene.ports.end(),
                                    [&](const auto& port) { return port.id == ch.at("port_id").get<std::string>(); });
        if (p == scene.ports.end())
            fail("gas_mesh", "Missing discharge port");
        const auto& owner = scene.cells[p->cell_index];
        V point{p->centroid_m.x, p->centroid_m.y, p->centroid_m.z};
        const int axis = p->surface[1] - 'x', u = (axis + 1) % 3, v = (axis + 2) % 3;
        const int local = ch.value("shell_thermal_volume", -1);
        if (local >= 0) {
            const auto n = owner.thermal_divisions;
            const int xyz[] = {local % n[0], (local / n[0]) % n[1], local / (n[0] * n[1])};
            const auto origin = center(box(owner));
            const auto edges = object_grid(scene, owner);
            for (int d : {u, v})
                point[d] = origin[d] + (edges[d][xyz[d]] + edges[d][xyz[d] + 1]) / 2;
            const auto opening = ch.value("damage_opening", J::object());
            if (opening.contains("valve")) {
                point[u] += opening["valve"]["center_m"][0].get<double>();
                point[v] += opening["valve"]["center_m"][1].get<double>();
            }
        }
        const V normal{p->normal.x, p->normal.y, p->normal.z};
        for (int d = 0; d < 3; ++d)
            point[d] += normal[d] * 1e-8;
        int target = -1;
        for (std::size_t i = 0; i < grid.size(); ++i) {
            bool inside = true;
            for (int d = 0; d < 3; ++d)
                inside &= point[d] >= grid[i].lo[d] - eps && point[d] <= grid[i].hi[d] + eps;
            if (inside) {
                target = int(i);
                break;
            }
        }
        if (target < 0)
            fail("gas_mesh",
                 "Opening is blocked by a solid or outside the case: " + ch.at("id").get<std::string>());
        ch["to"] = name(target);
    }
}

int connect_passages(J& net, const UniformGasGrid& lattice, const std::string& id, double cd) {
    const auto& grid = lattice.fragments;
    std::map<int, std::vector<int>> slots;
    for (int i = 0; i < int(grid.size()); ++i)
        slots[lattice.voxel[i]].push_back(i);
    const auto name = [&](std::size_t i) { return id + "-air-" + std::to_string(i); };
    // Nonconforming adjacency uses intersection area, not the larger face.
    int passages = 0;
    for (std::size_t i = 0; i < grid.size(); ++i)
        for (int axis = 0; axis < 3; ++axis) {
            const auto& n = lattice.divisions;
            const int strides[]{1, n[0], n[0] * n[1]};
            const int slot = lattice.voxel[i], coordinate = slot / strides[axis] % n[axis];
            // Include same-slot fragment contacts for component detection.
            // Across slots only the positive neighbour is visited, once.
            std::vector<int> candidates;
            for (int j : slots.at(slot))
                if (j > int(i))
                    candidates.push_back(j);
            if (coordinate + 1 < n[axis] && slots.contains(slot + strides[axis]))
                for (int j : slots.at(slot + strides[axis]))
                    candidates.push_back(j);
            for (int j : candidates) {
                const bool forward = std::abs(grid[i].hi[axis] - grid[j].lo[axis]) < eps;
                const bool reverse = std::abs(grid[j].hi[axis] - grid[i].lo[axis]) < eps;
                if (!forward && !reverse)
                    continue;
                V middle{}, extent{};
                const double area = overlap_face(grid[i], grid[j], axis,
                                                 forward ? grid[i].hi[axis] : grid[j].hi[axis], middle, extent);
                if (area <= 0)
                    continue;
                const double length = std::abs(center(grid[i])[axis] - center(grid[j])[axis]);
                V direction{};
                direction[axis] = forward ? 1 : -1;
                net["channels"].push_back({{"id", id + "-passage-" + std::to_string(passages++)},
                                           {"kind", "passage"},
                                           {"from", name(i)},
                                           {"to", name(j)},
                                           {"area_m2", area},
                                           {"opening_pressure_pa", 0},
                                           {"discharge_coefficient", cd},
                                           {"mixing_axis", axis},
                                           {"mixing_length_m", length},
                                           {"inertial_length_m", length},
                                           {"flow_direction", direction}});
            }
        }
    return passages;
}

std::pair<int, double> connect_solids(J& out, const Scenario& scene, const std::vector<Box>& grid,
                                      const Box& enclosure, const std::string& id, const std::string& seed_id,
                                      double h, double wall_h, const std::vector<EnclosureOpening>& holes,
                                      const J& battery_surface_law, const CavityMediumSpec& medium,
                                      const EnclosureFlowAnalysis& flow_analysis) {
    auto& net = out["gas_network"];
    const auto name = [&](std::size_t i) { return id + "-air-" + std::to_string(i); };
    auto& contacts = net["thermal_contacts"];
    if (contacts.is_null())
        contacts = J::array();
    contacts.erase(std::remove_if(contacts.begin(), contacts.end(),
                                  [&](const auto& c) { return c.at("compartment") == seed_id; }),
                   contacts.end());
    int surfaces = 0;
    double area_sum = 0;
    struct WettedPort {
        std::string port_id;
        double area = 0.;
    };
    std::vector<WettedPort> wetted_ports;
    double total_wetted_area = 0.;
    for (std::size_t i = 0; i < grid.size(); ++i)
        for (const auto& cell : scene.cells) {
            const auto solid = box(cell);
            for (int axis = 0; axis < 3; ++axis)
                for (int sign : {-1, 1}) {
                    const double plane = sign > 0 ? solid.hi[axis] : solid.lo[axis];
                    if (std::abs(plane - (sign > 0 ? grid[i].lo[axis] : grid[i].hi[axis])) > eps)
                        continue;
                    V middle{}, extent{};
                    double area = overlap_face(solid, grid[i], axis, plane, middle, extent);
                    const double support_area = area;
                    if (area <= 0)
                        continue;
                    const int u = (axis + 1) % 3, v = (axis + 2) % 3;
                    const auto origin = center(enclosure);
                    for (const auto& hole : holes)
                        if (hole.axis == axis &&
                            std::abs(plane - (hole.sign > 0 ? enclosure.hi[axis] : enclosure.lo[axis])) < eps)
                            area -= hole.overlap({middle[u] - extent[u] / 2 - origin[u],
                                                  middle[v] - extent[v] / 2 - origin[v]},
                                                 {middle[u] + extent[u] / 2 - origin[u],
                                                  middle[v] + extent[v] / 2 - origin[v]});
                    if (area <= 1e-16)
                        continue;
                    V normal{};
                    normal[axis] = sign;
                    const auto pid = id + "-gas-contact-" + std::to_string(surfaces++);
                    out["ports"].push_back({{"id", pid},
                                            {"cell_id", cell.id},
                                            {"surface", std::string(sign > 0 ? "+" : "-") + "xyz"[axis]},
                                            {"normal", normal},
                                            {"centroid_m", middle},
                                            {"area_m2", support_area},
                                            {"rectangle_m", {extent[u], extent[v]}}});
                    const bool wall = solid.lo[axis] >= enclosure.hi[axis] - eps ||
                                      solid.hi[axis] <= enclosure.lo[axis] + eps;
                    const auto law = !cell.shell_contents_id.empty() && !battery_surface_law.is_null()
                                         ? surface_law(battery_surface_law, area)
                                         : thermal_law((wall ? wall_h : h) * area);
                    J contact = {{"compartment", name(i)}, {"port_id", pid}, {"connectivity", law}};
                    if (!medium.is_liquid())
                        contact["gas_radiation_emissivity"] = 0.25;
                    contacts.push_back(std::move(contact));
                    area_sum += area;
                    if (medium.is_liquid() && !wall) {
                        wetted_ports.push_back({pid, area});
                        total_wetted_area += area;
                    }
                }
        }
    // Dielectric immersion cooling boundary in 3D CUDA: real convective rejection to the
    // dielectric fluid bath / active radiator or chiller loop across every wetted solid port,
    // using the exact same calibrated Graetz-Leveque slot correlation as LifecycleSolver.
    if (medium.is_liquid() && total_wetted_area > 1e-12) {
        const double flow_l_min =
            flow_analysis.forced_active ? std::max(0., flow_analysis.effective_flow_l_min) : 0.;

        // Build outer bounding footprints of every battery cell (including its shell walls)
        // so the fluid channel gap matches the real outer-wall-to-outer-wall spacing.
        std::vector<ImmersionCellFootprint> footprints;
        for (const auto& cell : scene.cells) {
            if (!cell.is_battery) continue;
            Box outer = box(cell);
            for (const auto& other : scene.cells) {
                if (other.shell_contents_id == cell.id) {
                    const auto sb = box(other);
                    for (int d = 0; d < 3; ++d) {
                        outer.lo[d] = std::min(outer.lo[d], sb.lo[d]);
                        outer.hi[d] = std::max(outer.hi[d], sb.hi[d]);
                    }
                }
            }
            ImmersionCellFootprint fp;
            fp.center_m = center(outer);
            fp.extents_m = {std::max(0.002, outer.hi[0] - outer.lo[0]),
                            std::max(0.002, outer.hi[1] - outer.lo[1]),
                            std::max(0.002, outer.hi[2] - outer.lo[2])};
            fp.is_cylinder = (cell.shape == ShapeKind::Cylinder);
            footprints.push_back(fp);
        }
        const auto flow_dir =
            flow_analysis.has_flow_direction ? flow_analysis.flow_dir : std::array<double, 3>{1., 0., 0.};
        const auto channel_geom = derive_immersion_channel_geometry(footprints, flow_dir);
        const double h_liq = compute_immersion_convection_h(medium, flow_l_min, channel_geom, 1.0);
        const double m_dot_cp = medium.density_kg_m3 * (flow_l_min / 60000.0) * medium.specific_heat_j_kg_k;
        double g_loop_total = 0.;
        if (flow_analysis.forced_active && m_dot_cp > 1e-6) {
            if (flow_analysis.circulation.loop_type == "closed_radiator") {
                const double g_rad = std::max(1.0, flow_analysis.circulation.radiator_g_w_k);
                g_loop_total = (m_dot_cp * g_rad) / (m_dot_cp + g_rad);
            } else {
                // Active chiller or open loop directly supplies coolant at inlet_temperature_k.
                g_loop_total = m_dot_cp;
            }
        } else {
            // Passive immersion bath: heat spreads into the large liquid thermal mass and case walls.
            const double dx = enclosure.hi[0] - enclosure.lo[0];
            const double dy = enclosure.hi[1] - enclosure.lo[1];
            const double dz = enclosure.hi[2] - enclosure.lo[2];
            const double case_area = 2. * (dx * dy + dy * dz + dx * dz);
            g_loop_total = std::max(15.0, 0.35 * medium.h_natural_w_m2_k * case_area);
        }
        const double t_sink_k = flow_analysis.inlet_temperature_k > 150.
                                    ? flow_analysis.inlet_temperature_k
                                    : medium.initial_temperature_k;
        if (!out.contains("boundaries") || !out["boundaries"].is_array())
            out["boundaries"] = J::array();
        int imm_idx = 0;
        for (const auto& wp : wetted_ports) {
            const double g_surf = h_liq * wp.area;
            const double g_loop_share = g_loop_total * (wp.area / total_wetted_area);
            const double g_eff = (g_surf * g_loop_share) / std::max(1e-12, g_surf + g_loop_share);
            if (g_eff > 1e-9) {
                out["boundaries"].push_back({{"id", id + "-immersion-" + std::to_string(imm_idx++)},
                                             {"port_id", wp.port_id},
                                             {"temperature_k", t_sink_k},
                                             {"conductance_w_per_k", g_eff}});
            }
        }
        out["metadata"]["immersion_channel"][id] = {
            {"gap_m", channel_geom.gap_m},
            {"channel_width_m", channel_geom.channel_width_m},
            {"channel_length_m", channel_geom.channel_length_m},
            {"parallel_channels", channel_geom.parallel_channels},
            {"h_liq_w_m2_k", h_liq},
            {"total_wetted_area_m2", total_wetted_area}};
    }
    return {surfaces, area_sum};
}

void connect_openings(J& out, const Scenario& scene, const std::vector<Box>& grid, const Box& enclosure,
                      const std::string& id, const J& spec, const std::vector<EnclosureOpening>& holes,
                      double seed_temp_k, double seed_o2) {
    const auto origin = center(enclosure);
    const auto ambient = spec.value("opening_ambient", J::object());
    object(ambient, "opening_ambient", {"pressure_pa", "temperature_k", "oxidizer_mass_fraction"});
    const double base_pressure = number(ambient.value("pressure_pa", 101325.), "ambient pressure", 1e-12, 1e12);
    const double base_temperature =
        number(ambient.value("temperature_k", 298.15), "ambient temperature", 1e-12, 1e9);
    const double base_oxygen = number(ambient.value("oxidizer_mass_fraction", .232), "ambient oxygen", 0, 1);

    // Evaluate medium & circulation directly from the enclosure mesh spec.
    J synth_exp = {{"assembly", {{"gas_meshes", {{id, spec}}}}}};
    const auto medium =
        spec.contains("cavity_medium")
            ? cavity_medium_from_json(spec.at("cavity_medium"), seed_temp_k, seed_o2)
            : cavity_medium_from_json(J::object(), seed_temp_k, seed_o2);
    const auto flow_analysis = analyze_enclosure_flow(synth_exp, id);
    out["metadata"]["enclosure_flow"][id] = {{"medium", cavity_medium_to_json(medium)},
                                             {"circulation", circulation_to_json(flow_analysis.circulation)},
                                             {"valid", flow_analysis.valid},
                                             {"forced_active", flow_analysis.forced_active},
                                             {"effective_flow_l_min", flow_analysis.effective_flow_l_min},
                                             {"effective_delta_p_pa", flow_analysis.effective_delta_p_pa},
                                             {"effective_pump_power_w", flow_analysis.effective_pump_power_w},
                                             {"inlet_velocity_m_s", flow_analysis.inlet_velocity_m_s},
                                             {"inlet_temperature_k", flow_analysis.inlet_temperature_k},
                                             {"has_flow_direction", flow_analysis.has_flow_direction},
                                             {"inlet_centroid_m", flow_analysis.inlet_centroid_m},
                                             {"outlet_centroid_m", flow_analysis.outlet_centroid_m},
                                             {"flow_dir", flow_analysis.flow_dir},
                                             {"flow_axis_label", flow_analysis.flow_axis_label},
                                             {"status_code", flow_analysis.status_code},
                                             {"message", flow_analysis.message}};

    struct BoundaryAccum {
        double area = 0.;
        double p_sum = 0.;
        double t_sum = 0.;
        double o2_sum = 0.;
        double buoy_sum = 0.;
        double buoy_len_sum = 0.;
        double relief_pa = 0.;
        bool has_open = false;
    };
    std::vector<BoundaryAccum> bounds(grid.size());
    std::map<std::string, double> removed;
    for (const auto& hole : holes) {
        const int axis = hole.axis, u = (axis + 1) % 3, v = (axis + 2) % 3;
        const double plane = hole.sign > 0 ? enclosure.hi[axis] : enclosure.lo[axis];
        const std::string wall_id = id + (hole.sign > 0 ? "-plus" : "-minus") + "xyz"[axis];
        const auto wall = std::find_if(scene.cells.begin(), scene.cells.end(),
                                       [&](const auto& c) { return c.id == wall_id; });
        if (wall == scene.cells.end())
            fail("opening", "Missing case wall: " + wall_id);

        // Determine physical boundary conditions for this opening role & cavity medium.
        double hole_p = base_pressure;
        double hole_t = base_temperature;
        double hole_o2 = medium.is_liquid() ? 0.0 : base_oxygen;
        double hole_relief = 0.0;
        if (hole.role == "pressure_relief") {
            hole_relief = std::max(base_pressure, hole.opening_pressure_pa);
        } else if (hole.role == "inlet") {
            if (medium.is_liquid()) {
                // Phase 1 liquid bath: closed to ambient air ingress; vents vapor/gas above +5 kPa gauge.
                hole_o2 = 0.0;
                hole_relief = base_pressure + 5000.0;
            } else if (flow_analysis.forced_active && flow_analysis.effective_delta_p_pa > 0.) {
                // Real 3D pressure-driven forced gas ventilation through existing conservative orifice operator.
                hole_p = base_pressure + std::clamp(flow_analysis.effective_delta_p_pa, 0.5, 50000.0);
                hole_t = flow_analysis.inlet_temperature_k;
                hole_o2 = medium.oxidizer_mass_fraction;
            } else {
                hole_o2 = medium.oxidizer_mass_fraction;
            }
        } else if (hole.role == "outlet") {
            if (medium.is_liquid()) {
                hole_o2 = 0.0;
                hole_relief = base_pressure + 5000.0;
            } else {
                hole_p = base_pressure;
                hole_o2 = medium.oxidizer_mass_fraction;
            }
        }

        const double hole_d_eq = std::sqrt(4.0 * std::max(0.0, hole.area()) / 3.14159265358979323846);
        const double hole_buoy = (!medium.is_liquid() && hole_relief == 0.0) ? 0.14 : 0.0;

        double assigned = 0.;
        for (std::size_t i = 0; i < grid.size(); ++i) {
            if (std::abs((hole.sign > 0 ? grid[i].hi[axis] : grid[i].lo[axis]) - plane) > eps)
                continue;
            const double a = hole.overlap({grid[i].lo[u] - origin[u], grid[i].lo[v] - origin[v]},
                                          {grid[i].hi[u] - origin[u], grid[i].hi[v] - origin[v]});
            if (a <= 0.)
                continue;
            assigned += a;
            auto& acc = bounds[i];
            acc.area += a;
            acc.p_sum += hole_p * a;
            acc.t_sum += hole_t * a;
            acc.o2_sum += hole_o2 * a;
            acc.buoy_sum += hole_buoy * a;
            acc.buoy_len_sum += hole_d_eq * a;
            if (hole_relief > 0.) {
                if (!acc.has_open)
                    acc.relief_pa = acc.relief_pa > 0. ? std::min(acc.relief_pa, hole_relief) : hole_relief;
            } else {
                acc.has_open = true;
                acc.relief_pa = 0.;
            }
        }
        if (std::abs(assigned - hole.area()) > std::max(1e-12, hole.area() * 1e-8))
            fail("opening", "Opening blocked by internal solids: " + hole.id);
        removed[wall_id] += hole.area();
        V position = origin;
        position[axis] = plane + hole.sign * wall->dimensions_m[axis];
        position[u] += hole.center[0];
        position[v] += hole.center[1];
        out["metadata"]["case_openings"].push_back({{"id", hole.id},
                                                    {"case_id", id},
                                                    {"wall_id", wall_id},
                                                    {"axis", axis},
                                                    {"sign", hole.sign},
                                                    {"circle", hole.circle},
                                                    {"center_m", position},
                                                    {"size_m", hole.size},
                                                    {"area_m2", assigned},
                                                    {"role", hole.role},
                                                    {"opening_pressure_pa", hole.opening_pressure_pa}});
    }
    for (auto& node : out["gas_network"]["compartments"])
        for (std::size_t i = 0; i < bounds.size(); ++i)
            if (bounds[i].area > 0 && node.at("id") == id + "-air-" + std::to_string(i)) {
                const auto& b = bounds[i];
                J ab = {{"pressure_pa", b.p_sum / b.area},
                        {"temperature_k", b.t_sum / b.area},
                        {"oxidizer_mass_fraction", b.o2_sum / b.area},
                        {"area_m2", b.area},
                        {"discharge_coefficient", spec.at("discharge_coefficient")},
                        {"renewal_flow_m3_s", 0.}};
                if (b.relief_pa > 0.)
                    ab["relief_pressure_pa"] = b.relief_pa;
                else if (b.buoy_sum > 0.) {
                    ab["buoyancy_exchange_coefficient"] = b.buoy_sum / b.area;
                    ab["buoyancy_length_m"] = b.buoy_len_sum / b.area;
                }
                node["ambient_boundary"] = std::move(ab);
            }
    for (auto& cell : out["cells"]) {
        const std::string cid = cell.at("id");
        if (!removed.contains(cid))
            continue;
        const auto& c =
            *std::find_if(scene.cells.begin(), scene.cells.end(), [&](const auto& c) { return c.id == cid; });
        const int axis = cid.back() - 'x', u = (axis + 1) % 3, v = (axis + 2) % 3;
        const double fraction = 1 - removed[cid] / (c.dimensions_m[u] * c.dimensions_m[v]);
        if (fraction <= 1e-8)
            fail("opening", "Opening removes the entire wall");
        cell["thermal"]["heat_capacity_j_per_k"] =
            cell["thermal"]["heat_capacity_j_per_k"].get<double>() * fraction;
        // Existing exterior cooling is optional. Its area shrinks with the wall,
        // but material coefficients never change.
        for (auto& boundary : out["boundaries"])
            if (boundary.value("port_id", "") == cid + ":outer") {
                if (boundary.contains("conductance_w_per_k"))
                    boundary["conductance_w_per_k"] =
                        boundary["conductance_w_per_k"].get<double>() * fraction;
                if (boundary.contains("connectivity"))
                    for (const char* key : {"background_conductance_w_per_k", "active_conductance_w_per_k"})
                        if (boundary["connectivity"].contains(key))
                            boundary["connectivity"][key] =
                                boundary["connectivity"][key].get<double>() * fraction;
            }
    }
}
} // namespace

void compile_gas_meshes(J& out, const J& meshes) {
    if (!meshes.is_object())
        fail("gas_meshes", "Expected object keyed by enclosure ID");
    for (const auto& [id, spec] : meshes.items()) {
        (void)contract_detail::id(J(id), "gas_mesh/id");
        object(spec, "gas_mesh",
               {"compartment", "inside_dimensions_m", "position_m", "maximum_cell_size_m", "surface_h_w_m2_k",
                "wall_h_w_m2_k", "discharge_coefficient", "openings", "opening_ambient",
                "battery_surface_connectivity_per_m2", "neighborhood", "cavity_medium", "circulation"},
               {"compartment", "inside_dimensions_m", "position_m", "maximum_cell_size_m", "surface_h_w_m2_k",
                "wall_h_w_m2_k", "discharge_coefficient"});
        const auto seed_id = text(spec.at("compartment"), "gas mesh compartment");
        const auto size = spec.at("inside_dimensions_m").get<V>(), position = spec.at("position_m").get<V>();
        const double step = number(spec.at("maximum_cell_size_m"), "gas mesh size", 1e-5, 10);
        const double h = number(spec.at("surface_h_w_m2_k"), "gas-solid h", 1e-12, 1e9);
        const double wall_h = number(spec.at("wall_h_w_m2_k"), "gas-wall h", 1e-12, 1e9);
        const double cd = number(spec.at("discharge_coefficient"), "gas discharge coefficient", 1e-12, 1);
        const auto battery_law = spec.value("battery_surface_connectivity_per_m2", J());
        if (!battery_law.is_null()) {
            object(battery_law, "battery gas surface law",
                   {"kind", "geometry_reference_logit", "background_conductance_w_per_k",
                    "active_conductance_w_per_k", "destroyed_background_conductance_w_per_k",
                    "destroyed_active_conductance_w_per_k", "endpoint_damage_weight"},
                   {"kind", "geometry_reference_logit", "background_conductance_w_per_k",
                    "active_conductance_w_per_k"});
            if (battery_law.at("kind") != "directed_geometry")
                fail("battery gas surface law", "Expected directed_geometry");
            number(battery_law.at("geometry_reference_logit"), "gas surface logit", -40, 40);
            for (const auto* key :
                 {"background_conductance_w_per_k", "active_conductance_w_per_k",
                  "destroyed_background_conductance_w_per_k", "destroyed_active_conductance_w_per_k"})
                if (battery_law.contains(key))
                    number(battery_law.at(key), "gas surface conductance per area", 0, 1e9);
            if (battery_law.contains("endpoint_damage_weight"))
                number(battery_law.at("endpoint_damage_weight"), "gas surface damage weight", 0, 1);
        }
        const auto holes = parse_enclosure_openings(spec);
        Box enclosure;
        for (int d = 0; d < 3; ++d) {
            if (!std::isfinite(size[d]) || size[d] <= 0 || !std::isfinite(position[d]))
                fail("gas_mesh", "Invalid dimensions");
            enclosure.lo[d] = position[d] - size[d] / 2;
            enclosure.hi[d] = position[d] + size[d] / 2;
        }
        const auto scene = scenario_from_json(out);
        auto& net = out["gas_network"];
        auto& nodes = net["compartments"];
        auto seed_it =
            std::find_if(nodes.begin(), nodes.end(), [&](const auto& n) { return n.at("id") == seed_id; });
        if (seed_it == nodes.end() || seed_it->contains("contents_id") ||
            seed_it->contains("ambient_boundary") || seed_it->contains("thermal_binding"))
            fail("gas_mesh", "Template must be a closed free-space compartment");
        const J seed = *seed_it;
        for (const auto& node : nodes)
            if (node.at("id").get<std::string>().starts_with(id + "-air-"))
                fail("gas_mesh", "Generated compartment ID collision");
        const auto uniform = uniform_gas_grid(enclosure, scene, step);
        const std::vector<Box>& grid = uniform.fragments;
        if (grid.empty())
            fail("gas_mesh", "No accessible gas volume");
        const auto name = [&](std::size_t i) { return id + "-air-" + std::to_string(i); };
        const double original_volume = seed.at("volume_m3");
        const double seed_temp_k = seed.value("initial_temperature_k", 298.15);
        const double seed_o2 = seed.value("initial_oxidizer_mass_fraction", 0.232);
        const bool has_explicit_medium = spec.contains("cavity_medium") && spec.at("cavity_medium").is_object();
        const auto medium = has_explicit_medium
                                ? cavity_medium_from_json(spec.at("cavity_medium"), seed_temp_k, seed_o2)
                                : cavity_medium_from_json(J::object(), seed_temp_k, seed_o2);
        J synth_exp = {{"assembly", {{"gas_meshes", {{id, spec}}}}}};
        const auto flow_analysis = analyze_enclosure_flow(synth_exp, id);
        nodes.erase(seed_it);
        double total_volume = 0;
        for (std::size_t i = 0; i < grid.size(); ++i) {
            J node = seed;
            const double vol = volume(grid[i]);
            total_volume += vol;
            node["id"] = name(i);
            node["volume_m3"] = vol;
            for (const char* key : {"initial_mass_kg", "initial_chemical_j"})
                if (node.contains(key))
                    node[key] = seed.at(key).get<double>() * vol / original_volume;
            if (has_explicit_medium) {
                node["initial_oxidizer_mass_fraction"] = medium.oxidizer_mass_fraction;
                if (medium.initial_temperature_k > 150. && seed_temp_k > 150.) {
                    node["initial_temperature_k"] = medium.initial_temperature_k;
                    if (node.contains("initial_mass_kg"))
                        node["initial_mass_kg"] =
                            node.at("initial_mass_kg").get<double>() * (seed_temp_k / medium.initial_temperature_k);
                }
            }
            nodes.push_back(node);
            out["metadata"]["gas_volume_geometry"][name(i)] = {{"low_m", grid[i].lo}, {"high_m", grid[i].hi}};
        }
        route_outlets(net, scene, grid, id, seed_id);
        const int passages = connect_passages(net, uniform, id, cd);
        const auto [surfaces, area_sum] =
            connect_solids(out, scene, grid, enclosure, id, seed_id, h, wall_h, holes, battery_law, medium,
                           flow_analysis);
        connect_openings(out, scene, grid, enclosure, id, spec, holes, seed_temp_k, seed_o2);
        out["metadata"]["resolved_gas_meshes"][id] = {
            {"cells", grid.size()},
            {"passages", passages},
            {"contacts", surfaces},
            {"free_volume_m3", total_volume},
            {"solid_contact_area_m2", area_sum},
            {"maximum_cell_size_m", step},
            {"geometry", "axis-aligned solids; cylinders retain declared equal-volume prism approximation"}};
        merge_uniform_gas(out, uniform, id);
        const bool kinetic = out["gas_network"]
                                 .value("directional_memory", J::object())
                                 .value("angular_closure", std::string{}) == "gaussian";
        const int neighborhood = spec.value("neighborhood", kinetic ? 26 : 6);
        if (neighborhood != 6 && neighborhood != 26)
            fail("gas_mesh", "neighborhood must be 6 or 26");
        if (neighborhood == 26)
            connect_uniform_26(out, uniform, id, cd);
        else
            out["metadata"]["resolved_gas_meshes"][id]["neighborhood"] = 6;
    }
}
} // namespace battery::contract_detail
