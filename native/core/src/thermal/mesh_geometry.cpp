// Layer 3 (Discretization & Topology): Geometric transforms, port face-patch
// projection, gas channel aperture area, and material-barrier validation.

#include "thermal_mesh_internal.hpp"
#include "battery_native/thermal/object_grid.hpp"

namespace battery {

double gas_channel_area(const Scenario& s, const GasChannel& ch) {
    if (!ch.opening.enabled)
        return ch.area_m2;
    const auto p =
        std::find_if(s.ports.begin(), s.ports.end(), [&](const auto& p) { return p.id == ch.port_id; });
    if (p == s.ports.end())
        throw std::runtime_error("Stochastic rupture has no panel port");
    const auto& panel = s.cells.at(ch.shell_object);
    if (panel.control_volumes) {
        double area = 0.;
        for (const auto& f : panel.control_volumes->faces)
            if (f.b < 0 && f.boundary == p->surface &&
                (ch.shell_thermal_volume < 0 || f.a == ch.shell_thermal_volume))
                area += f.area_m2;
        if (!(area > 0) || (ch.area_m2 != 0 && std::abs(ch.area_m2 - area) > area * 1e-9))
            throw std::runtime_error("Invalid physical curved aperture area");
        return area;
    }
    const int count = panel.thermal_divisions[0] * panel.thermal_divisions[1] * panel.thermal_divisions[2];
    if (ch.shell_thermal_volume < -1 || ch.shell_thermal_volume >= count)
        throw std::runtime_error("Invalid shell thermal volume");
    double area = p->area_m2;
    if (ch.shell_thermal_volume >= 0) {
        const auto grid = object_grid(s, panel);
        const auto q = grid_coordinates(panel, ch.shell_thermal_volume);
        const int axis = p->surface[1] - 'x', u = (axis + 1) % 3, v = (axis + 2) % 3;
        area = (grid[u][q[u] + 1] - grid[u][q[u]]) * (grid[v][q[v] + 1] - grid[v][q[v]]);
    }
    if (!std::isfinite(ch.area_m2) || ch.area_m2 < 0 ||
        (ch.area_m2 > 0 && std::abs(ch.area_m2 - area) > area * 1e-9))
        throw std::runtime_error("Stochastic rupture area is determined by its whole shell panel; remove "
                                 "the obsolete area_m2 ceiling and recalibrate");
    return area;
}

namespace thermal_detail {

V rotate(const CellConfig& c, V v, bool inverse) {
    const auto& q = c.orientation_xyzw;
    double norm = 0;
    for (double x : q)
        norm += x * x;
    if (!std::isfinite(norm) || norm < 1e-20)
        throw std::runtime_error("Invalid orientation: " + c.id);
    const double s = (inverse ? -1.0 : 1.0) / std::sqrt(norm);
    V u{q[0] * s, q[1] * s, q[2] * s};
    const double w = q[3] / std::sqrt(norm);
    V cross{u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
    V twice{u[1] * cross[2] - u[2] * cross[1], u[2] * cross[0] - u[0] * cross[2],
            u[0] * cross[1] - u[1] * cross[0]};
    for (int i = 0; i < 3; ++i)
        v[i] += 2 * (w * cross[i] + twice[i]);
    return v;
}

V local_point(const CellConfig& c, Vec3 p) {
    auto v = xyz(p), origin = xyz(c.position_m);
    for (int i = 0; i < 3; ++i)
        v[i] -= origin[i];
    return rotate(c, v, true);
}

// Named planar face. Port area alone has no aspect ratio: full-face ports use
// the actual rectangle, smaller ports use an explicitly documented square.
std::vector<Patch> face_patches(const Scenario& s, const ThermalMesh& m, const PortConfig& p) {
    const auto& c = s.cells[p.cell_index];
    if (c.control_volumes) {
        std::vector<Patch> result;
        for (const auto& f : c.control_volumes->faces) {
            if (f.b >= 0 || f.boundary != p.surface)
                continue;
            Patch patch{};
            patch.volume = m.object_offsets[p.cell_index] + f.a;
            patch.physical_face = &f;
            patch.axis = f.material_axis;
            patch.area = f.area_m2;
            patch.half_resistance =
                c.isothermal ? 0. : f.distance_a_m / c.conductivity_w_per_m_k[f.material_axis];
            const auto& volume = c.control_volumes->volumes[f.a];
            const double lo[]{volume.bounds_low.x, volume.bounds_low.y, volume.bounds_low.z};
            const double hi[]{volume.bounds_high.x, volume.bounds_high.y, volume.bounds_high.z};
            for (int k = 0; k < 3; ++k) {
                patch.lo[k] = lo[k];
                patch.hi[k] = hi[k];
            }
            result.push_back(patch);
        }
        double area = 0.;
        for (const auto& patch : result)
            area += patch.area;
        if (result.empty() || std::abs(area - p.area_m2) > 1e-8 * p.area_m2)
            throw std::runtime_error("Explicit mesh port must name a complete physical surface: " + p.id);
        return result;
    }
    if (p.surface.size() != 2 || (p.surface[0] != '+' && p.surface[0] != '-') || p.surface[1] < 'x' ||
        p.surface[1] > 'z')
        throw std::runtime_error("CUDA mesh needs a named planar face (+x/-x/+y/-y/+z/-z): " + p.id);
    const int axis = p.surface[1] - 'x', u = (axis + 1) % 3, v = (axis + 2) % 3;
    const int sign = p.surface[0] == '+' ? 1 : -1;
    const auto center = local_point(c, p.centroid_m);
    const auto normal = rotate(c, xyz(p.normal), true);
    if (std::abs(center[axis] - sign * c.dimensions_m[axis] / 2) > 1e-6 ||
        std::abs(normal[axis] - sign) > 1e-6 || std::abs(normal[u]) + std::abs(normal[v]) > 1e-6)
        throw std::runtime_error("Port geometry does not match its face: " + p.id);
    positive(p.area_m2, "port area");
    const double face_area = c.dimensions_m[u] * c.dimensions_m[v];
    if (p.area_m2 > face_area * (1 + 1e-6))
        throw std::runtime_error("Port larger than face: " + p.id);
    const bool full = std::abs(p.area_m2 - face_area) < face_area * 1e-6;
    const bool rect = p.rectangle_m[0] != 0 || p.rectangle_m[1] != 0;
    if (rect && (p.rectangle_m[0] <= 0 || p.rectangle_m[1] <= 0 ||
                 std::abs(p.rectangle_m[0] * p.rectangle_m[1] - p.area_m2) > p.area_m2 * 1e-8))
        throw std::runtime_error("Invalid explicit rectangular port: " + p.id);
    const double hu = rect ? p.rectangle_m[0] / 2 : full ? c.dimensions_m[u] / 2 : std::sqrt(p.area_m2) / 2;
    const double hv = rect ? p.rectangle_m[1] / 2 : full ? c.dimensions_m[v] / 2 : std::sqrt(p.area_m2) / 2;
    const double cu = full && !rect ? 0 : center[u], cv = full && !rect ? 0 : center[v];
    if (std::abs(cu) + hu > c.dimensions_m[u] / 2 + 1e-8 || std::abs(cv) + hv > c.dimensions_m[v] / 2 + 1e-8)
        throw std::runtime_error("Square port exceeds face; supply a smaller patch: " + p.id);
    std::vector<Patch> result;
    for (int j = m.object_offsets[p.cell_index]; j < m.object_offsets[p.cell_index + 1]; ++j) {
        const auto& volume = m.volumes[j];
        const auto x = xyz(volume.local_center_m), dx = xyz(volume.size_m);
        if (std::abs(x[axis] + sign * dx[axis] / 2 - sign * c.dimensions_m[axis] / 2) > 1e-8)
            continue;
        Patch patch{};
        patch.volume = j;
        patch.axis = axis;
        for (int k = 0; k < 3; ++k) {
            patch.lo[k] = x[k] - dx[k] / 2;
            patch.hi[k] = x[k] + dx[k] / 2;
        }
        patch.lo[u] = std::max(patch.lo[u], cu - hu);
        patch.hi[u] = std::min(patch.hi[u], cu + hu);
        patch.lo[v] = std::max(patch.lo[v], cv - hv);
        patch.hi[v] = std::min(patch.hi[v], cv + hv);
        patch.area = std::max(0.0, patch.hi[u] - patch.lo[u]) * std::max(0.0, patch.hi[v] - patch.lo[v]);
        patch.half_resistance =
            c.isothermal ? 0
                         : dx[axis] / (2 * c.conductivity_w_per_m_k[axis]); // divide by overlap area later
        if (patch.area > 0)
            result.push_back(patch);
    }
    if (result.empty())
        throw std::runtime_error("Empty port: " + p.id);
    return result;
}

// A fixture wall has no battery owner. Reuse the same aperture/work operator,
// but require explicit, opposite gas-film incidences on THIS local wall voxel.
// This does not relax the separate battery-casing bypass checks in MassMesh.
void validate_material_barrier(const Scenario& s, const ThermalMesh& m, const GasChannel& ch,
                               const PortConfig& outward, const PortMap& ports) {
    const auto& wall = s.cells.at(ch.shell_object);
    if (!s.gas_model.split_transport || wall.is_battery || !wall.shell_contents_id.empty() || !ch.rupture ||
        !ch.opening.enabled || !ch.opening.stochastic_front || ch.shell_thermal_volume < 0 || ch.to < 0)
        throw std::runtime_error(
            "Material barrier needs a passive local stochastic plate and two explicit gas volumes");
    for (const int endpoint : {ch.from, ch.to}) {
        const auto& gas = s.gas_compartments.at(endpoint);
        if (gas.owner_cell >= 0 || (gas.thermal_cell >= 0 && s.cells.at(gas.thermal_cell).is_battery))
            throw std::runtime_error("Material barrier cannot replace a battery casing");
    }
    const int k = m.object_offsets.at(ch.shell_object) + ch.shell_thermal_volume;
    for (const int endpoint : {ch.from, ch.to}) {
        int found = 0;
        for (const auto& contact : s.gas_contacts) {
            if (contact.thermal_volume != ch.shell_thermal_volume)
                continue;
            const auto entry = ports.find(contact.port_id);
            if (entry == ports.end())
                continue;
            const auto& face = *entry->second;
            if (face.cell_index != outward.cell_index || face.surface.size() != 2 ||
                face.surface[1] != outward.surface[1] ||
                ((face.surface[0] == outward.surface[0]) != (endpoint == ch.to)))
                continue;
            if (contact.compartment != endpoint)
                throw std::runtime_error(
                    "Material barrier patch has ambiguous gas neighbours; split its surface geometry first");
            for (const auto& patch : face_patches(s, m, face))
                if (patch.volume == k) {
                    const auto& volume = m.volumes.at(k);
                    const auto size = xyz(volume.size_m);
                    const int axis = patch.axis;
                    const double full = size[(axis + 1) % 3] * size[(axis + 2) % 3];
                    if (std::abs(patch.area - full) <= full * 1e-9)
                        ++found;
                }
        }
        if (found != 1)
            throw std::runtime_error(
                "Material barrier must join unique opposite gas contacts covering the same local wall patch");
    }
}

} // namespace thermal_detail
} // namespace battery
