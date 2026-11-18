#include "battery_native/geometry/control_volume_geometry.hpp"
#include "battery_native/thermal/state_geometry.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace battery::geometry {
namespace {
constexpr double pi = 3.14159265358979323846;
constexpr const char* labels[]{"+x", "+y", "-x", "-y"};
void name_quadrants(ControlVolumes& geometry) {
    for (auto& f : geometry.faces)
        if (f.b < 0 && f.boundary == "outer") {
            double angle = std::atan2(f.center.y, f.center.x) + pi / 4;
            if (angle < 0)
                angle += 2 * pi;
            f.boundary = labels[std::min(3, int(angle / (pi / 2)))];
        }
}
} // namespace
void add_cylindrical_shell(Scenario& s, const ShellConfig& spec) {
    const auto found =
        std::find_if(s.cells.begin(), s.cells.end(), [&](const auto& c) { return c.id == spec.contents_id; });
    if (found == s.cells.end())
        throw std::invalid_argument("Missing cylindrical contents");
    const int core = found - s.cells.begin();
    const auto contents = *found;
    if (contents.shape != ShapeKind::Cylinder || contents.dimensions_m.size() != 2 ||
        contents.orientation_xyzw != std::array<double, 4>{0, 0, 0, 1})
        throw std::invalid_argument("Cylindrical shell currently requires an upright cylinder");
    const auto n = contents.thermal_divisions;
    if (n[1] < 8 || n[1] % 4 != 0)
        throw std::invalid_argument("Cylindrical shell needs angular divisions divisible by four and >=8");
    if (spec.surface_divisions != std::array<int, 3>{0, 0, 0} && spec.surface_divisions != n)
        throw std::invalid_argument("Independent cylinder shell refinement needs explicit surface remapping");
    const double r = contents.dimensions_m[0], h = contents.dimensions_m[1];
    auto cg = std::make_shared<ControlVolumes>(cylinder(r, h, n[0], n[1], n[2], 0, -pi / 4, 7 * pi / 4));
    name_quadrants(*cg);
    s.cells[core].control_volumes = cg;
    const auto property = [](double local, double common) {
        const double v = local > 0 ? local : common;
        if (!std::isfinite(v) || v <= 0)
            throw std::invalid_argument("Invalid cylindrical shell property");
        return v;
    };
    const double bottom = property(spec.plates[4].thickness_m, spec.thickness_m);
    const double top = property(spec.plates[5].thickness_m, spec.thickness_m);
    const double total_height = h + bottom + top, offset_z = (top - bottom) / 2;
    // Mechanics has its own surface grid. Do NOT refine the thermal casing:
    // square cap pixels and near-square arc-length × height barrel pixels
    // carry only fracture state. An odd cap grid includes a central square.
    int cap_across = std::max(7, int(std::ceil(n[1] / pi)));
    if (cap_across % 2 == 0)
        ++cap_across;
    const int side_angles = std::max(16, n[1]);
    const double side_pitch = 2 * pi * r / side_angles;
    // Keep the existing axial gas-route boundaries on pixel edges.
    const int side_rows = n[2] * std::max(1, int(std::round(total_height / side_pitch / n[2])));
    if (cap_across > 255 || side_rows > 256)
        throw std::invalid_argument("Cylindrical shell pixel grid exceeds geometry limits");
    int side[4];
    const auto port = [&](int object, const std::string& surface, const std::string& id) {
        PortConfig p;
        p.id = id;
        p.cell_index = object;
        p.cell_id = s.cells[object].id;
        p.kind = "contact";
        p.surface = surface;
        const auto& cell = s.cells[object];
        for (const auto& f : cell.control_volumes->faces)
            if (f.b < 0 && f.boundary == surface) {
                p.area_m2 += f.area_m2;
                p.centroid_m.x += f.center.x * f.area_m2;
                p.centroid_m.y += f.center.y * f.area_m2;
                p.centroid_m.z += f.center.z * f.area_m2;
                p.normal = f.normal;
            }
        if (!(p.area_m2 > 0))
            throw std::runtime_error("Empty curved surface: " + id);
        p.centroid_m.x = p.centroid_m.x / p.area_m2 + cell.position_m.x;
        p.centroid_m.y = p.centroid_m.y / p.area_m2 + cell.position_m.y;
        p.centroid_m.z = p.centroid_m.z / p.area_m2 + cell.position_m.z;
        s.ports.push_back(p);
        return s.ports.size() - 1;
    };
    const auto link = [&](int pa, int pb, double area, double conductance) {
        InterfaceConfig edge;
        const auto& a = s.ports[pa];
        const auto& b = s.ports[pb];
        edge.id = a.id + "--" + b.id;
        edge.port_a = a.id;
        edge.port_b = b.id;
        edge.cell_a = a.cell_index;
        edge.cell_b = b.cell_index;
        edge.material_a = s.cells[a.cell_index].material_id;
        edge.material_b = s.cells[b.cell_index].material_id;
        edge.interface_material = "physical-casing-contact";
        edge.point_a_m = a.centroid_m;
        edge.point_b_m = b.centroid_m;
        edge.law = reference_directed_connectivity(area * conductance);
        edge.law.destroyed_background_conductance_w_per_k =
            area * conductance * spec.destroyed_conductance_factor;
        edge.law.destroyed_active_conductance_w_per_k = 0.;
        s.interfaces.push_back(edge);
    };
    const auto panel = [&](const std::string& label, ControlVolumes geometry, Vec3 pos,
                           std::array<int, 3> counts) {
        const int axis = label[1] - 'x', index = 2 * axis + (label[0] == '+');
        const auto& physical = spec.plates[index];
        CellConfig c;
        c.id = contents.id + ":case:" + label;
        c.is_battery = false;
        c.material_id = spec.material_id;
        c.shell_contents_id = contents.id;
        c.position_m = pos;
        c.thermal_divisions = counts;
        c.dimensions_m = {2 * (r + spec.thickness_m), 2 * (r + spec.thickness_m), total_height};
        c.control_volumes = std::make_shared<ControlVolumes>(std::move(geometry));
        c.heat_capacity_j_per_k = 0.;
        for (const auto& v : c.control_volumes->volumes)
            c.heat_capacity_j_per_k += v.measure_m3;
        c.heat_capacity_j_per_k *= property(physical.density_kg_m3, spec.density_kg_m3) *
                                   property(physical.specific_heat_j_kg_k, spec.specific_heat_j_kg_k);
        c.initial_temperature_k =
            spec.initial_temperature_k > 0 ? spec.initial_temperature_k : contents.initial_temperature_k;
        c.conductivity_w_per_m_k = spec.conductivity_w_per_m_k;
        c.damage_onset_k = spec.damage_onset_k;
        c.damage_rate_at_onset_per_s = spec.damage_rate_per_s;
        c.damage_temperature_scale_k = spec.damage_scale_k;
        c.has_bulk_connectivity = true;
        c.bulk_connectivity = reference_directed_connectivity(1.);
        c.bulk_connectivity.destroyed_background_conductance_w_per_k = spec.destroyed_conductance_factor;
        c.bulk_connectivity.destroyed_active_conductance_w_per_k = 0.;
        const int id = s.cells.size();
        s.cells.push_back(std::move(c));
        return id;
    };
    for (int q = 0; q < 4; ++q) {
        const std::string label = labels[q];
        const int index = 2 * (label[1] - 'x') + (label[0] == '+');
        const double thickness = property(spec.plates[index].thickness_m, spec.thickness_m);
        auto grid = cylinder(r + thickness, total_height, 1, n[1] / 4, n[2], r, -pi / 4 + q * pi / 2,
                             -pi / 4 + (q + 1) * pi / 2);
        for (auto& f : grid.faces)
            if (f.b < 0) {
                if (f.boundary == "outer")
                    f.boundary = label;
                if (f.boundary == "inner")
                    f.boundary = "inner";
            }
        auto pos = contents.position_m;
        pos.z += offset_z;
        side[q] = panel(label, std::move(grid), pos, {1, n[1] / 4, n[2]});
        auto fracture = cylinder(r + thickness, total_height, 1, side_angles / 4, side_rows, r,
                                 -pi / 4 + q * pi / 2, -pi / 4 + (q + 1) * pi / 2);
        for (auto& f : fracture.faces)
            if (f.boundary == "outer") f.boundary = label;
        s.cells[side[q]].fracture_volumes = std::make_shared<ControlVolumes>(std::move(fracture));
        const int a = port(core, label, contents.id + ":case:" + label + ":contents");
        const int b = port(side[q], "inner", contents.id + ":case:" + label + ":inner");
        link(a, b, r * pi / 2 * h, spec.contents_contact_h);
        port(side[q], label, contents.id + ":case:" + label + ":outer");
    }
    for (int sign : {-1, 1}) {
        const std::string label = sign > 0 ? "+z" : "-z";
        const double thickness = sign > 0 ? top : bottom;
        auto grid = cylinder(r, thickness, n[0], n[1], 1, 0, -pi / 4, 7 * pi / 4);
        name_quadrants(grid);
        auto pos = contents.position_m;
        pos.z += sign * (h + thickness) / 2;
        const int c = panel(label, std::move(grid), pos, {n[0], n[1], 1});
        s.cells[c].fracture_volumes = std::make_shared<ControlVolumes>(pixel_disk(r, thickness, cap_across));
        const int a = port(core, label, contents.id + ":case:" + label + ":contents");
        const int b = port(c, sign > 0 ? "-z" : "+z", contents.id + ":case:" + label + ":inner");
        link(a, b, pi * r * r, spec.contents_contact_h);
        port(c, label, contents.id + ":case:" + label + ":outer");
        for (int q = 0; q < 4; ++q) {
            const int cp = port(c, labels[q], s.cells[c].id + ":seam:" + std::to_string(q));
            const int sp = port(side[q], "inner", s.cells[side[q]].id + ":cap-seam:" + label);
            link(cp, sp, r * pi / 2 * thickness, spec.seam_contact_h);
        }
    }
    for (int q = 0; q < 4; ++q) {
        const int a = port(side[q], "angle_end", s.cells[side[q]].id + ":seam:end");
        const int b = port(side[(q + 1) % 4], "angle_begin", s.cells[side[(q + 1) % 4]].id + ":seam:begin");
        link(a, b, std::min(s.ports[a].area_m2, s.ports[b].area_m2), spec.seam_contact_h);
    }
}
} // namespace battery::geometry
