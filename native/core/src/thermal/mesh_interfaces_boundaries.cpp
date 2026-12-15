// Layer 3 (Discretization & Topology): Inter-object thermal interface pairing
// (lumped heaters, radiative, curved, planar) and ambient boundary binding.

#include "thermal_mesh_internal.hpp"
#include "battery_native/thermal/radiation.hpp"

#include <limits>

namespace battery::thermal_detail {

void build_interfaces_and_boundaries(const Scenario& s, ThermalMesh& m, const PortMap& ports) {
    m.interface_offsets.push_back(0);
    std::unordered_map<std::string, double> radiative_port_area;
    for (std::size_t j = 0; j < s.interfaces.size(); ++j) {
        const auto& e = s.interfaces[j];
        if ((is_enclosed(s, e.cell_a) && s.cells[e.cell_b].shell_contents_id != s.cells[e.cell_a].id) ||
            (is_enclosed(s, e.cell_b) && s.cells[e.cell_a].shell_contents_id != s.cells[e.cell_b].id))
            throw std::runtime_error("External thermal contact cannot bypass the physical casing: " + e.id);
        if (!ports.contains(e.port_a) || !ports.contains(e.port_b))
            throw std::runtime_error("Missing contact port: " + e.id);
        const auto& pa = *ports.at(e.port_a);
        const auto& pb = *ports.at(e.port_b);
        const auto& ca = s.cells[e.cell_a];
        const auto& cb = s.cells[e.cell_b];
        if (e.radiative) {
            if (!std::isfinite(e.radiation_exchange_area_m2) || e.radiation_exchange_area_m2 <= 0. ||
                !std::isfinite(e.effective_emissivity) || e.effective_emissivity < 0. ||
                e.effective_emissivity > 1. || !std::isfinite(e.radiation_temperature_limit_k) ||
                e.radiation_temperature_limit_k <= 0. ||
                ca.initial_temperature_k > e.radiation_temperature_limit_k ||
                cb.initial_temperature_k > e.radiation_temperature_limit_k || e.initial_damage != 0. ||
                e.initial_phase != EdgePhase::Low)
                throw std::runtime_error("Invalid finite radiative interface: " + e.id);
            for (const auto* port : {&pa, &pb}) {
                radiative_port_area[port->id] += e.radiation_exchange_area_m2;
                if (radiative_port_area[port->id] > port->area_m2 * (1. + 1e-9))
                    throw std::runtime_error("Radiative view factors exceed port area: " + port->id);
            }
        }
        if (e.lumped_heater) {
            const bool heater = ca.material_id == "external-resistive-heater" || ca.material_id == "heater" ||
                                std::any_of(s.heating_protocols.begin(), s.heating_protocols.end(),
                                            [&](const auto& p) { return p.heater_id == ca.id; });
            if (!heater || ca.is_battery || ca.conversion.enabled || e.radiative ||
                m.object_offsets[e.cell_a + 1] - m.object_offsets[e.cell_a] != 1)
                throw std::runtime_error("Lumped contact requires one nonreactive heater volume: " + e.id);
            (void)face_patches(s, m, pa);
            const auto receiver = face_patches(s, m, pb);
            double target_area = 0.;
            for (const auto& patch : receiver)
                target_area += patch.area;
            positive(target_area, "lumped heater target area");
            for (const auto& patch : receiver) {
                ThermalLink link;
                link.a = m.object_offsets[e.cell_a];
                link.b = patch.volume;
                link.interface_index = static_cast<int>(j);
                link.law = e.law;
                link.weight = patch.area / target_area;
                link.geometry_axis = patch.axis;
                if (!e.has_endpoint_response) {
                    link.law.endpoint_a = ca.surface_connectivity;
                    link.law.endpoint_b = cb.surface_connectivity;
                }
                link.series_resistance_k_per_w = patch.half_resistance / (pa.area_m2 * link.weight);
                link.series_resistance_a_k_per_w = 0.;
                link.initial.l0_m =
                    e.initial_phase == EdgePhase::Destroyed ? e.law.destroyed_l0_m : e.law.l0_m;
                link.initial.l_m = e.initial_l_m;
                link.initial.damage = e.initial_damage;
                link.initial.phase = e.initial_phase;
                link.maximum_g = maximum_g(link.law) * link.weight;
                m.interface_links.push_back(static_cast<int>(m.links.size()));
                m.links.push_back(link);
            }
            m.interface_offsets.push_back(static_cast<int>(m.interface_links.size()));
            continue;
        }
        if (e.radiative && (ca.control_volumes || cb.control_volumes)) {
            const auto a = face_patches(s, m, pa), b = face_patches(s, m, pb);
            double area_a = 0., area_b = 0.;
            for (const auto& p : a)
                area_a += p.area;
            for (const auto& p : b)
                area_b += p.area;
            for (const auto& aa : a)
                for (const auto& bb : b) {
                    ThermalLink link;
                    link.a = aa.volume;
                    link.b = bb.volume;
                    link.interface_index = static_cast<int>(j);
                    link.weight = (aa.area / area_a) * (bb.area / area_b);
                    link.geometry_axis = aa.axis;
                    link.law = reference_directed_connectivity(0.);
                    link.law.radiation_coefficient_w_per_k4 = stefan_boltzmann_w_m2_k4 *
                                                              e.effective_emissivity *
                                                              e.radiation_exchange_area_m2;
                    link.law.radiation_temperature_limit_k = e.radiation_temperature_limit_k;
                    link.series_resistance_a_k_per_w = aa.half_resistance / (aa.area * bb.area / area_b);
                    link.series_resistance_k_per_w = link.series_resistance_a_k_per_w +
                                                     bb.half_resistance / (bb.area * aa.area / area_a);
                    link.maximum_g = maximum_g(link.law) * link.weight;
                    m.interface_links.push_back(static_cast<int>(m.links.size()));
                    m.links.push_back(link);
                }
            m.interface_offsets.push_back(static_cast<int>(m.interface_links.size()));
            continue;
        }
        if (ca.control_volumes || cb.control_volumes) {
            if (!ca.control_volumes || !cb.control_volumes)
                throw std::runtime_error(
                    "Curved-to-planar contact needs explicit intersection geometry: " + e.id);
            const auto a = face_patches(s, m, pa), b = face_patches(s, m, pb);
            const int first = static_cast<int>(m.links.size());
            double area_sum = 0.;
            for (const auto& aa : a)
                for (const auto& bb : b) {
                    const double area = geometry::cylindrical_face_overlap(
                        *aa.physical_face, ca.position_m, *bb.physical_face, cb.position_m);
                    if (area <= 1e-18)
                        continue;
                    ThermalLink link;
                    link.a = aa.volume;
                    link.b = bb.volume;
                    link.interface_index = static_cast<int>(j);
                    link.law = e.law;
                    link.weight = area;
                    link.geometry_axis = aa.axis;
                    link.series_resistance_a_k_per_w = aa.half_resistance / area;
                    link.series_resistance_k_per_w = (aa.half_resistance + bb.half_resistance) / area;
                    if (!e.has_endpoint_response) {
                        link.law.endpoint_a = ca.surface_connectivity;
                        link.law.endpoint_b = cb.surface_connectivity;
                    }
                    link.initial.l0_m = e.law.l0_m;
                    link.initial.l_m = e.initial_l_m;
                    link.initial.damage = e.initial_damage;
                    link.initial.phase = e.initial_phase;
                    m.links.push_back(link);
                    area_sum += area;
                }
            if (!(area_sum > 0))
                throw std::runtime_error("Empty curved contact: " + e.id);
            for (int k = first; k < static_cast<int>(m.links.size()); ++k) {
                m.links[k].weight /= area_sum;
                m.links[k].maximum_g = maximum_g(m.links[k].law) * m.links[k].weight;
                m.interface_links.push_back(k);
            }
            m.interface_offsets.push_back(static_cast<int>(m.interface_links.size()));
            continue;
        }

        // Parallel aligned material frames, including a shared rigid rotation.
        for (int k = 0; k < 3; ++k) {
            V axis{};
            axis[k] = 1;
            auto ra = rotate(ca, axis), rb = rotate(cb, axis);
            for (int d = 0; d < 3; ++d)
                if (std::abs(ra[d] - rb[d]) > 1e-7)
                    throw std::runtime_error("Contact mesher requires aligned local frames: " + e.id);
        }
        auto a = face_patches(s, m, pa), b = face_patches(s, m, pb);
        if (a.front().axis != b.front().axis || pa.surface[0] == pb.surface[0])
            throw std::runtime_error("Contact faces must oppose: " + e.id);
        const int axis = a.front().axis, u = (axis + 1) % 3, v = (axis + 2) % 3;
        auto shift = local_point(ca, cb.position_m);
        const int first = static_cast<int>(m.links.size());
        double total_area = 0;
        for (const auto& aa : a)
            for (const auto& bb : b) {
                const double du =
                    std::min(aa.hi[u], bb.hi[u] + shift[u]) - std::max(aa.lo[u], bb.lo[u] + shift[u]);
                const double dv =
                    std::min(aa.hi[v], bb.hi[v] + shift[v]) - std::max(aa.lo[v], bb.lo[v] + shift[v]);
                const double roundoff = 64 * std::numeric_limits<double>::epsilon() *
                                        std::max({ca.dimensions_m[u], ca.dimensions_m[v], cb.dimensions_m[u],
                                                  cb.dimensions_m[v]});
                if (du <= roundoff || dv <= roundoff)
                    continue;
                ThermalLink link;
                link.a = aa.volume;
                link.b = bb.volume;
                link.interface_index = static_cast<int>(j);
                link.law = e.law;
                link.weight = du * dv;
                if (e.radiative) {
                    link.law = reference_directed_connectivity(0.);
                    link.law.radiation_coefficient_w_per_k4 =
                        stefan_boltzmann_w_m2_k4 * e.effective_emissivity * e.radiation_exchange_area_m2;
                    link.law.radiation_temperature_limit_k = e.radiation_temperature_limit_k;
                }
                link.geometry_axis = axis;
                if (!e.has_endpoint_response) {
                    link.law.endpoint_a = ca.surface_connectivity;
                    link.law.endpoint_b = cb.surface_connectivity;
                }
                link.series_resistance_k_per_w = (aa.half_resistance + bb.half_resistance) / (du * dv);
                link.series_resistance_a_k_per_w = aa.half_resistance / (du * dv);
                link.initial.l0_m =
                    e.initial_phase == EdgePhase::Destroyed ? e.law.destroyed_l0_m : e.law.l0_m;
                link.initial.l_m = e.initial_l_m;
                link.initial.damage = e.initial_damage;
                link.initial.phase = e.initial_phase;
                total_area += link.weight;
                m.links.push_back(link);
            }
        if (total_area <= 0)
            throw std::runtime_error("Contact patches do not overlap: " + e.id);
        for (int k = first; k < static_cast<int>(m.links.size()); ++k) {
            auto& link = m.links[k];
            link.weight /= total_area;
            link.maximum_g = maximum_g(link.law) * link.weight;
            m.interface_links.push_back(k);
        }
        m.interface_offsets.push_back(static_cast<int>(m.interface_links.size()));
    }

    for (std::size_t boundary_index = 0; boundary_index < s.boundaries.size(); ++boundary_index) {
        const auto& boundary = s.boundaries[boundary_index];
        if (boundary.radiative) {
            if (!std::isfinite(boundary.effective_emissivity) || boundary.effective_emissivity < 0. ||
                boundary.effective_emissivity > 1. || !std::isfinite(boundary.radiating_area_fraction) ||
                boundary.radiating_area_fraction <= 0. || boundary.radiating_area_fraction > 1. ||
                !std::isfinite(boundary.radiation_temperature_limit_k) ||
                boundary.radiation_temperature_limit_k <= 0. ||
                boundary.temperature_k > boundary.radiation_temperature_limit_k ||
                boundary.has_connectivity || boundary.conductance_w_per_k != 0.)
                throw std::runtime_error("Invalid exclusive radiative boundary");
        }
        const auto& profile = boundary.temperature_profile;
        if (!profile.empty()) {
            if (profile.size() < 2 || profile.front()[0] != 0 || profile.back()[0] < s.settings.duration_s)
                throw std::runtime_error("Boundary profile must cover [0, duration]: " + boundary.id);
            double previous = -1;
            for (const auto& point : profile) {
                if (!std::isfinite(point[0]) || point[0] <= previous)
                    throw std::runtime_error("Boundary profile time must increase: " + boundary.id);
                positive(point[1], "boundary profile temperature");
                previous = point[0];
                if (boundary.radiative && point[1] > boundary.radiation_temperature_limit_k)
                    throw std::runtime_error(
                        "Radiative reservoir exceeds its declared numerical temperature domain");
            }
        }
        if (!ports.contains(boundary.port_id))
            throw std::runtime_error("Missing boundary port");
        const auto& port = *ports.at(boundary.port_id);
        if (is_enclosed(s, port.cell_index))
            throw std::runtime_error("External boundary cannot bypass the physical casing");
        const auto& c = s.cells[port.cell_index];
        std::vector<Patch> patches;
        if (port.surface == "case") {
            for (int axis = 0; axis < 3; ++axis)
                for (int sign : {-1, 1}) {
                    PortConfig face = port;
                    face.surface = std::string(sign > 0 ? "+" : "-") + "xyz"[axis];
                    V pt{}, nm{};
                    pt[axis] = sign * c.dimensions_m[axis] / 2;
                    nm[axis] = sign;
                    pt = rotate(c, pt);
                    nm = rotate(c, nm);
                    face.centroid_m = {pt[0] + c.position_m.x, pt[1] + c.position_m.y,
                                       pt[2] + c.position_m.z};
                    face.normal = {nm[0], nm[1], nm[2]};
                    face.area_m2 = c.dimensions_m[(axis + 1) % 3] * c.dimensions_m[(axis + 2) % 3];
                    auto part = face_patches(s, m, face);
                    patches.insert(patches.end(), part.begin(), part.end());
                }
        } else
            patches = face_patches(s, m, port);
        double area = 0;
        for (const auto& p : patches)
            area += p.area;
        if (!std::isfinite(boundary.conductance_w_per_k) || boundary.conductance_w_per_k < 0)
            throw std::runtime_error("Invalid boundary G");
        positive(boundary.temperature_k, "boundary temperature");
        for (const auto& p : patches) {
            auto link = reference_link(p.volume, -1, boundary.conductance_w_per_k * p.area / area);
            if (boundary.radiative) {
                if (m.volumes[p.volume].initial_temperature_k > boundary.radiation_temperature_limit_k)
                    throw std::runtime_error(
                        "Initial radiating solid exceeds its declared numerical temperature domain");
                link.law = reference_directed_connectivity(0.);
                link.weight = p.area / area;
                link.law.radiation_coefficient_w_per_k4 = stefan_boltzmann_w_m2_k4 *
                                                          boundary.effective_emissivity *
                                                          boundary.radiating_area_fraction * area;
                link.law.radiation_temperature_limit_k = boundary.radiation_temperature_limit_k;
            }
            link.geometry_axis = p.axis;
            if (boundary.has_connectivity) {
                link.law = boundary.connectivity;
                link.weight = p.area / area;
                link.initial.l0_m = link.law.l0_m;
                link.initial.l_m = link.law.l_low_m;
            }
            link.law.endpoint_a = c.surface_connectivity;
            link.law.endpoint_b = boundary.remote_surface_connectivity;
            link.series_resistance_k_per_w = p.half_resistance / p.area;
            if (boundary.radiative)
                link.series_resistance_k_per_w /= boundary.radiating_area_fraction;
            link.series_resistance_a_k_per_w = link.series_resistance_k_per_w;
            link.boundary_temperature_k = boundary.temperature_k;
            add_link(m, link);
            m.links.back().boundary_index = static_cast<int>(boundary_index);
        }
    }
}

} // namespace battery::thermal_detail
