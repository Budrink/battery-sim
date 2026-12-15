#include "battery_native/contracts/experiment_contract.hpp"
#include "battery_native/scenario_document.hpp"
#include "contract_internal.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <map>
#include <set>

namespace battery {
using namespace contract_detail;

namespace {
struct BatteryEnvelope {
    std::string id;
    bool cylinder = false;
    std::array<double, 3> center{};
    double radius = 0.;
    std::array<double, 3> half{}; // half-extents (for cylinder: radius, radius, height/2)
};

void validate_no_battery_overlaps(const J& batteries, const ModelCatalog& models) {
    std::vector<BatteryEnvelope> envs;
    envs.reserve(batteries.size());
    for (const auto& b : batteries) {
        const auto key = std::make_pair(b.at("model_id").get<std::string>(), b.at("model_revision").get<std::string>());
        const auto it = models.find(key);
        if (it == models.end()) continue;
        const auto& m = it->second;
        const auto& g = m.at("geometry");
        const auto& d = g.at("dimensions_m");
        const double shell_t = (m.contains("shell") && m.at("shell").is_object())
                                   ? m.at("shell").value("thickness_m", 0.)
                                   : 0.;
        BatteryEnvelope env;
        env.id = b.at("id").get<std::string>();
        const auto& p = b.at("pose").at("position_m");
        env.center = {p.at(0).get<double>(), p.at(1).get<double>(), p.at(2).get<double>()};
        env.cylinder = g.at("kind").get<std::string>() == "cylinder";
        if (env.cylinder) {
            env.radius = d.at(0).get<double>() + shell_t;
            env.half = {env.radius, env.radius, 0.5 * d.at(1).get<double>() + shell_t};
        } else {
            env.half = {0.5 * d.at(0).get<double>() + shell_t,
                        0.5 * d.at(1).get<double>() + shell_t,
                        0.5 * d.at(2).get<double>() + shell_t};
        }
        envs.push_back(std::move(env));
    }
    constexpr double kTolM = 1e-4; // 0.1 mm tolerance: touching allowed, interpenetration rejected
    for (std::size_t i = 0; i < envs.size(); ++i) {
        for (std::size_t j = i + 1; j < envs.size(); ++j) {
            const auto& a = envs[i];
            const auto& b = envs[j];
            const double dz_gap = std::abs(a.center[2] - b.center[2]) - (a.half[2] + b.half[2]);
            if (dz_gap >= -kTolM) continue;
            double xy_gap = 0.;
            if (a.cylinder && b.cylinder) {
                xy_gap = std::hypot(a.center[0] - b.center[0], a.center[1] - b.center[1]) - (a.radius + b.radius);
            } else if (!a.cylinder && !b.cylinder) {
                const double dx_gap = std::abs(a.center[0] - b.center[0]) - (a.half[0] + b.half[0]);
                const double dy_gap = std::abs(a.center[1] - b.center[1]) - (a.half[1] + b.half[1]);
                xy_gap = std::max(dx_gap, dy_gap);
            } else {
                const auto& cyl = a.cylinder ? a : b;
                const auto& box = a.cylinder ? b : a;
                const double cx = std::clamp(cyl.center[0], box.center[0] - box.half[0], box.center[0] + box.half[0]);
                const double cy = std::clamp(cyl.center[1], box.center[1] - box.half[1], box.center[1] + box.half[1]);
                xy_gap = std::hypot(cyl.center[0] - cx, cyl.center[1] - cy) - cyl.radius;
            }
            const double penetration = -std::max(xy_gap, dz_gap);
            if (penetration > kTolM) {
                char buf[160];
                std::snprintf(buf, sizeof(buf),
                              "Batteries %s and %s intersect by %.2f mm; battery surfaces cannot overlap",
                              a.id.c_str(), b.id.c_str(), penetration * 1000.0);
                fail("assembly/batteries", buf);
            }
        }
    }
}

// Analytical view factor for two equal parallel opposed rectangles W x H at gap g
// (Incropera & DeWitt / Howell). Exact for both close (F -> 1) and far (F -> W*H/(pi*g^2)).
double parallel_rect_view_factor(double w, double h, double g) {
    if (!(w > 0. && h > 0. && g > 0.))
        return 0.;
    constexpr double kPi = 3.14159265358979323846;
    const double x = w / g;
    const double y = h / g;
    const double sx = std::sqrt(1. + x * x);
    const double sy = std::sqrt(1. + y * y);
    const double term = 0.5 * std::log(((1. + x * x) * (1. + y * y)) / (1. + x * x + y * y)) +
                        x * sy * std::atan(x / sy) + y * sx * std::atan(y / sx) -
                        x * std::atan(x) - y * std::atan(y);
    return std::clamp((2. / (kPi * x * y)) * term, 0., 1.);
}

// Analytical Hottel view factor for two parallel cylinders (radius sum R_sum, center distance S).
double parallel_cylinder_view_factor(double center_dist, double radius_sum) {
    if (!(center_dist > 0. && radius_sum > 0.))
        return 0.;
    constexpr double kPi = 3.14159265358979323846;
    const double x = std::max(1.000001, center_dist / radius_sum);
    return std::clamp((std::sqrt(x * x - 1.) + std::asin(1. / x) - x) / kPi, 0., 0.5);
}

struct ObstacleBox {
    std::string id;
    std::array<double, 3> lo{}, hi{};
};

bool segment_hits_box(const std::array<double, 3>& p0, const std::array<double, 3>& p1,
                      const ObstacleBox& b) {
    double tmin = 0.0, tmax = 1.0;
    for (int d = 0; d < 3; ++d) {
        const double dir = p1[d] - p0[d];
        if (std::abs(dir) < 1e-12) {
            if (p0[d] < b.lo[d] || p0[d] > b.hi[d])
                return false;
        } else {
            double t1 = (b.lo[d] - p0[d]) / dir;
            double t2 = (b.hi[d] - p0[d]) / dir;
            if (t1 > t2)
                std::swap(t1, t2);
            tmin = std::max(tmin, t1);
            tmax = std::min(tmax, t2);
            if (tmin > tmax)
                return false;
        }
    }
    // Exclude endpoints grazing the target surfaces themselves.
    return tmax > 1e-3 && tmin < 1.0 - 1e-3;
}

// Universal inter-cell thermal radiation (Stefan-Boltzmann) for all multi-cell assemblies.
// Uses analytical view factors from actual cell geometry and the calibrated steel-can
// effective emissivity (0.844), skipping pairs already wired with explicit radiation or
// occluded by another cell / insulation pad.
void append_intercell_radiation(J& out, const J& a, const J& n, const ModelCatalog& models) {
    constexpr double kCalibratedCanEmissivity = 0.844;
    constexpr double kTempLimitK = 4000.0;
    constexpr double kPi = 3.14159265358979323846;

    struct RadCell {
        std::string id;
        bool cylinder = false;
        bool curved_mesh = false;
        std::array<double, 3> center{};
        std::array<double, 4> orient{0., 0., 0., 1.};
        double phys_radius = 0.;
        double phys_height = 0.;
        std::array<double, 3> thermal_half{}; // outer shell half-extents of the thermal prism/cylinder
        std::array<double, 3> face_area{};    // area of +/-x, +/-y, +/-z outer shell ports
    };

    std::vector<RadCell> cells;
    std::vector<ObstacleBox> obstacles;
    const auto& nb = n.at("batteries");
    for (const auto& b : a.at("batteries")) {
        const auto bid = b.at("id").get<std::string>();
        const auto key = std::make_pair(b.at("model_id").get<std::string>(), b.at("model_revision").get<std::string>());
        const auto it = models.find(key);
        if (it == models.end()) continue;
        const auto& m = it->second;
        if (!m.contains("shell") || m.at("shell").is_null()) continue;
        const double shell_t = m.at("shell").value("thickness_m", 0.);
        const auto& g = m.at("geometry");
        const auto& d = g.at("dimensions_m");
        const auto& p = b.at("pose").at("position_m");
        const auto& q = b.at("pose").at("orientation_xyzw");

        RadCell rc;
        rc.id = bid;
        rc.center = {p.at(0).get<double>(), p.at(1).get<double>(), p.at(2).get<double>()};
        rc.orient = {q.at(0).get<double>(), q.at(1).get<double>(), q.at(2).get<double>(), q.at(3).get<double>()};
        rc.cylinder = g.at("kind").get<std::string>() == "cylinder";

        // Determine actual thermal geometry (equal-volume prism approximation vs true curved cylinder)
        bool has_prism_approx = false;
        std::array<double, 3> core_dims{};
        if (nb.contains(bid) && nb.at(bid).contains("geometry_approximation") &&
            nb.at(bid).at("geometry_approximation").is_object()) {
            const auto& ag = nb.at(bid).at("geometry_approximation").at("geometry");
            if (ag.value("kind", "") == "prismatic") {
                has_prism_approx = true;
                const auto& ad = ag.at("dimensions_m");
                core_dims = {ad.at(0).get<double>(), ad.at(1).get<double>(), ad.at(2).get<double>()};
            }
        }
        if (rc.cylinder) {
            rc.phys_radius = d.at(0).get<double>() + shell_t;
            rc.phys_height = d.at(1).get<double>() + 2. * shell_t;
            rc.curved_mesh = !has_prism_approx;
            if (has_prism_approx) {
                const double lx = core_dims[0] + 2. * shell_t;
                const double ly = core_dims[1] + 2. * shell_t;
                const double lz = core_dims[2] + 2. * shell_t;
                rc.thermal_half = {0.5 * lx, 0.5 * ly, 0.5 * lz};
                rc.face_area = {ly * lz, lx * lz, lx * ly};
            } else {
                rc.thermal_half = {rc.phys_radius, rc.phys_radius, 0.5 * rc.phys_height};
                const double q_lat = 0.5 * kPi * rc.phys_radius * rc.phys_height;
                const double cap = kPi * rc.phys_radius * rc.phys_radius;
                rc.face_area = {q_lat, q_lat, cap};
            }
        } else {
            const double lx = d.at(0).get<double>() + 2. * shell_t;
            const double ly = d.at(1).get<double>() + 2. * shell_t;
            const double lz = d.at(2).get<double>() + 2. * shell_t;
            rc.phys_height = lz;
            rc.phys_radius = 0.5 * std::max(lx, ly);
            rc.thermal_half = {0.5 * lx, 0.5 * ly, 0.5 * lz};
            rc.face_area = {ly * lz, lx * lz, lx * ly};
        }
        ObstacleBox ob;
        ob.id = bid;
        for (int k = 0; k < 3; ++k) {
            // Shrink slightly so touching edges do not falsely occlude adjacent cells
            const double h = std::max(1e-5, rc.thermal_half[k] - 1e-4);
            ob.lo[k] = rc.center[k] - h;
            ob.hi[k] = rc.center[k] + h;
        }
        obstacles.push_back(ob);
        cells.push_back(std::move(rc));
    }
    if (cells.size() < 2)
        return;

    // Passive obstacles (insulation/conductor pads, partitions) block direct radiative sight lines.
    // Thin foil heaters (< 0.5 mm) mounted flush on a cell wall are excluded so they don't
    // shadow non-adjacent gaps, while real pads (>= 0.5 mm) act as radiation shields.
    for (const auto& pc : a.value("passive_cells", J::array())) {
        if (!pc.contains("geometry") || !pc.contains("pose")) continue;
        const auto& g = pc.at("geometry");
        if (g.value("kind", "") != "prismatic") continue;
        const auto& d = g.at("dimensions_m");
        const double lx = d.at(0).get<double>(), ly = d.at(1).get<double>(), lz = d.at(2).get<double>();
        if (std::min({lx, ly, lz}) < 5e-4) continue;
        const auto& p = pc.at("pose").at("position_m");
        const std::array<double, 3> c{p.at(0).get<double>(), p.at(1).get<double>(), p.at(2).get<double>()};
        ObstacleBox ob;
        ob.id = pc.at("id").get<std::string>();
        ob.lo = {c[0] - 0.5 * lx, c[1] - 0.5 * ly, c[2] - 0.5 * lz};
        ob.hi = {c[0] + 0.5 * lx, c[1] + 0.5 * ly, c[2] + 0.5 * lz};
        obstacles.push_back(ob);
    }

    // Track pairs and port areas already covered by explicit radiative interfaces (e.g. FSRI30 can-rad).
    auto cell_of_port = [](const std::string& pid) -> std::string {
        const auto pos = pid.find(":case:");
        return pos == std::string::npos ? pid : pid.substr(0, pos);
    };
    std::set<std::pair<std::string, std::string>> existing_pairs;
    std::map<std::string, double> used_port_area;
    for (const auto& iface : out.at("interfaces")) {
        if (!iface.contains("radiation")) continue;
        const std::string pa = iface.value("port_a", std::string{});
        const std::string pb = iface.value("port_b", std::string{});
        std::string ca = cell_of_port(pa), cb = cell_of_port(pb);
        if (ca > cb) std::swap(ca, cb);
        existing_pairs.emplace(ca, cb);
        const double area = iface.at("radiation").value("exchange_area_m2", 0.);
        used_port_area[pa] += area;
        used_port_area[pb] += area;
    }

    // Preserve fixtures that already declare calibrated explicit inter-cell radiation (e.g. FSRI30).
    if (!existing_pairs.empty())
        return;

    struct Candidate {
        std::string id, port_a, port_b;
        double area_m2 = 0.;
        double max_port_a = 0., max_port_b = 0.;
    };
    std::vector<Candidate> candidates;
    std::map<std::string, double> new_port_area;

    for (std::size_t i = 0; i < cells.size(); ++i) {
        for (std::size_t j = i + 1; j < cells.size(); ++j) {
            const auto& ca = cells[i];
            const auto& cb = cells[j];
            if (ca.orient != cb.orient) continue;
            std::string ka = ca.id, kb = cb.id;
            if (ka > kb) std::swap(ka, kb);
            if (existing_pairs.contains({ka, kb})) continue;

            const double dx = cb.center[0] - ca.center[0];
            const double dy = cb.center[1] - ca.center[1];
            const double dz = cb.center[2] - ca.center[2];
            const double overlap_z = std::min(ca.center[2] + ca.thermal_half[2], cb.center[2] + cb.thermal_half[2]) -
                                     std::max(ca.center[2] - ca.thermal_half[2], cb.center[2] - cb.thermal_half[2]);

            // Vertical (+z <-> -z) end-cap radiation for multi-layer stacked cells (blocked by inter-layer pads).
            if (overlap_z <= 1e-4) {
                const double overlap_x =
                    std::min(ca.center[0] + ca.thermal_half[0], cb.center[0] + cb.thermal_half[0]) -
                    std::max(ca.center[0] - ca.thermal_half[0], cb.center[0] - cb.thermal_half[0]);
                const double overlap_y =
                    std::min(ca.center[1] + ca.thermal_half[1], cb.center[1] + cb.thermal_half[1]) -
                    std::max(ca.center[1] - ca.thermal_half[1], cb.center[1] - cb.thermal_half[1]);
                if (overlap_x <= 1e-4 || overlap_y <= 1e-4)
                    continue;
                const double sign_z = dz >= 0. ? 1. : -1.;
                const double gap_z = std::abs(dz) - (ca.thermal_half[2] + cb.thermal_half[2]);
                const double max_z_reach = 2.5 * std::max(ca.phys_radius, cb.phys_radius) * 2.0;
                if (gap_z < -1e-4 || gap_z > max_z_reach)
                    continue;

                const double x_mid =
                    0.5 * (std::max(ca.center[0] - ca.thermal_half[0], cb.center[0] - cb.thermal_half[0]) +
                           std::min(ca.center[0] + ca.thermal_half[0], cb.center[0] + cb.thermal_half[0]));
                const double y_mid =
                    0.5 * (std::max(ca.center[1] - ca.thermal_half[1], cb.center[1] - cb.thermal_half[1]) +
                           std::min(ca.center[1] + ca.thermal_half[1], cb.center[1] + cb.thermal_half[1]));
                std::array<double, 3> p0{x_mid, y_mid, ca.center[2] + sign_z * ca.thermal_half[2]};
                std::array<double, 3> p1{x_mid, y_mid, cb.center[2] - sign_z * cb.thermal_half[2]};
                bool blocked = false;
                for (const auto& ob : obstacles) {
                    if (ob.id == ca.id || ob.id == cb.id) continue;
                    if (segment_hits_box(p0, p1, ob)) {
                        blocked = true;
                        break;
                    }
                }
                if (blocked)
                    continue;

                const double g_eff = std::max(2e-4, gap_z);
                double ex_area = 0.;
                if (ca.cylinder && cb.cylinder) {
                    // Coaxial parallel disks of radius r at spacing g_eff, scaled by XY overlap fraction.
                    const double r = std::min(ca.phys_radius, cb.phys_radius);
                    const double R = r / g_eff;
                    const double S = 2.0 + 1.0 / (R * R);
                    const double f = std::clamp(0.5 * (S - std::sqrt(std::max(0.0, S * S - 4.0))), 0.0, 1.0);
                    const double xy_frac =
                        std::clamp((overlap_x * overlap_y) / std::max(1e-12, 4.0 * r * r), 0.0, 1.0);
                    ex_area = f * xy_frac * (kPi * r * r);
                } else {
                    const double f = parallel_rect_view_factor(overlap_x, overlap_y, g_eff);
                    ex_area = f * (overlap_x * overlap_y);
                }
                if (!(ex_area > 1e-9))
                    continue;

                const std::string fa = sign_z > 0. ? "+z" : "-z";
                const std::string fb = sign_z > 0. ? "-z" : "+z";
                const std::string port_a = ca.id + ":case:" + fa + ":outer";
                const std::string port_b = cb.id + ":case:" + fb + ":outer";
                const double max_a = 0.98 * ca.face_area[2];
                const double max_b = 0.98 * cb.face_area[2];
                ex_area = std::min({ex_area, max_a, max_b});
                candidates.push_back({"auto-can-rad-z:" + ca.id + "--" + cb.id, port_a, port_b, ex_area, max_a, max_b});
                new_port_area[port_a] += ex_area;
                new_port_area[port_b] += ex_area;
                continue;
            }

            const int axis = std::abs(dx) >= std::abs(dy) ? 0 : 1;
            const int perp = 1 - axis;
            const double sign = (axis == 0 ? dx : dy) >= 0. ? 1. : -1.;

            // Planar thermal meshes require non-zero 2D projection overlap between opposed faces.
            const double overlap_perp =
                std::min(ca.center[perp] + ca.thermal_half[perp], cb.center[perp] + cb.thermal_half[perp]) -
                std::max(ca.center[perp] - ca.thermal_half[perp], cb.center[perp] - cb.thermal_half[perp]);
            if ((!ca.curved_mesh && !cb.curved_mesh) && overlap_perp <= 1e-5) continue;

            const double dist_xy = std::hypot(dx, dy);
            const double gap = (ca.cylinder && cb.cylinder)
                                   ? (dist_xy - (ca.phys_radius + cb.phys_radius))
                                   : (std::abs(axis == 0 ? dx : dy) - (ca.thermal_half[axis] + cb.thermal_half[axis]));
            const double max_reach = 2.5 * std::max(ca.phys_radius, cb.phys_radius) * 2.0;
            if (gap > max_reach) continue;

            // Line-of-sight occlusion check from facing surface center to facing surface center
            std::array<double, 3> p0 = ca.center, p1 = cb.center;
            p0[axis] += sign * ca.thermal_half[axis];
            p1[axis] -= sign * cb.thermal_half[axis];
            const double z_mid = 0.5 * (std::max(ca.center[2] - ca.thermal_half[2], cb.center[2] - cb.thermal_half[2]) +
                                        std::min(ca.center[2] + ca.thermal_half[2], cb.center[2] + cb.thermal_half[2]));
            p0[2] = p1[2] = z_mid;
            bool blocked = false;
            for (const auto& ob : obstacles) {
                if (ob.id == ca.id || ob.id == cb.id) continue;
                if (segment_hits_box(p0, p1, ob)) {
                    blocked = true;
                    break;
                }
            }
            if (blocked) continue;

            double ex_area = 0.;
            if (ca.cylinder && cb.cylinder) {
                const double f = parallel_cylinder_view_factor(dist_xy, ca.phys_radius + cb.phys_radius);
                ex_area = f * (2. * kPi * std::min(ca.phys_radius, cb.phys_radius) * overlap_z);
            } else {
                const double w = std::max(1e-4, overlap_perp);
                const double g_eff = std::max(2e-4, gap);
                const double f = parallel_rect_view_factor(w, overlap_z, g_eff);
                ex_area = f * (w * overlap_z);
            }
            if (!(ex_area > 1e-9)) continue;

            const std::string fa = (sign > 0. ? "+" : "-") + std::string(1, "xy"[axis]);
            const std::string fb = (sign > 0. ? "-" : "+") + std::string(1, "xy"[axis]);
            const std::string port_a = ca.id + ":case:" + fa + ":outer";
            const std::string port_b = cb.id + ":case:" + fb + ":outer";

            const double max_a = 0.98 * ca.face_area[axis];
            const double max_b = 0.98 * cb.face_area[axis];
            ex_area = std::min({ex_area, max_a, max_b});

            candidates.push_back({"auto-can-rad:" + ca.id + "--" + cb.id, port_a, port_b, ex_area, max_a, max_b});
            new_port_area[port_a] += ex_area;
            new_port_area[port_b] += ex_area;
        }
    }

    // Enforce view-factor closure: used_port_area + sum(scaled new candidates) <= 0.98 * port area.
    for (auto& cand : candidates) {
        double scale = 1.0;
        const double avail_a = std::max(0.0, cand.max_port_a - used_port_area[cand.port_a]);
        const double avail_b = std::max(0.0, cand.max_port_b - used_port_area[cand.port_b]);
        if (new_port_area[cand.port_a] > avail_a && new_port_area[cand.port_a] > 0.)
            scale = std::min(scale, avail_a / new_port_area[cand.port_a]);
        if (new_port_area[cand.port_b] > avail_b && new_port_area[cand.port_b] > 0.)
            scale = std::min(scale, avail_b / new_port_area[cand.port_b]);
        cand.area_m2 *= scale;
        if (!(cand.area_m2 > 1e-9)) continue;
        out["interfaces"].push_back({{"id", cand.id},
                                     {"port_a", cand.port_a},
                                     {"port_b", cand.port_b},
                                     {"material_a", "steel"},
                                     {"material_b", "steel"},
                                     {"interface_material", "can-view-radiation"},
                                     {"radiation",
                                      {{"exchange_area_m2", cand.area_m2},
                                       {"effective_emissivity", kCalibratedCanEmissivity},
                                       {"temperature_limit_k", kTempLimitK}}}});
    }
}

// Universal vent-gas combustion kinetics (R3) for all assemblies with a gas network.
// In inert atmospheres (oxidizer_mass_fraction = 0), combustion naturally produces 0 W;
// in air (23.2% O2), vented electrolyte vapor oxidizes using the same calibrated kinetics
// across every rig unless an explicit combustion law is already declared.
void ensure_default_gas_combustion(J& out) {
    if (!out.contains("gas_network") || !out.at("gas_network").is_object())
        return;
    auto& gn = out["gas_network"];
    if (gn.contains("combustion"))
        return;
    if (!gn.contains("compartments") || !gn.at("compartments").is_array() || gn.at("compartments").empty())
        return;
    for (const auto& c : gn.at("compartments"))
        if (c.is_object() && c.contains("reaction_rate_per_s"))
            return;
    gn["combustion"] = {{"ignition_temperature_k", 0.0},
                        {"oxidizer_heat_j_per_kg", 18000000.0},
                        {"reaction_activation_j_per_mol", 108593.40900746596},
                        {"reaction_rate_per_s", 4.870523234847711},
                        {"reaction_reference_k", 600.0}};
}

// Universal O2-limited post-runaway solid residue oxidation (carbon smoldering in air).
// Identically zero in sealed/inert N2 environments (oxidizer_kg == 0) and before runaway
// (residue_kg == 0). Applied uniformly to all r1-r2-r3 battery cells unless explicitly declared.
void ensure_default_residue_oxidation(J& out) {
    if (!out.contains("cells") || !out.at("cells").is_array())
        return;
    for (auto& cell : out["cells"]) {
        if (!cell.is_object() || cell.value("role", "") != "battery")
            continue;
        if (!cell.contains("conversion") || !cell.at("conversion").is_object())
            continue;
        auto& conv = cell["conversion"];
        if (conv.value("chemistry", "") != "r1-r2-r3")
            continue;
        if (conv.contains("residue_oxidation"))
            continue;
        conv["residue_oxidation"] = {{"activation_j_per_mol", 80000.0},
                                     {"heat_j_per_kg", 32800000.0},
                                     {"o2_per_kg", 2.667},
                                     {"rate_per_s", 0.15},
                                     {"reference_k", 700.0}};
    }
}

J compile_normalized(const J& e, const J& network = nullptr) {
    object(e, "document",
           {"format", "version", "id", "name", "provenance", "battery_models", "assembly", "conditions",
            "numerics", "measurements", "metadata"},
           {"format", "version", "id", "name", "provenance", "battery_models", "assembly", "conditions",
            "numerics", "measurements"});
    if (e.at("format") != "battery-sim.experiment" || e.at("version") != 1 ||
        !e.at("version").is_number_integer())
        fail("document", "unsupported format/version");
    id(e.at("id"), "experiment/id");
    text(e.at("name"), "experiment/name");
    provenance(e.at("provenance"));
    array(e.at("battery_models"), "battery_models");
    ModelCatalog models;
    for (const auto& m : e.at("battery_models")) {
        model(m);
        if (!models
                 .emplace(std::make_pair(m.at("id").get<std::string>(), m.at("revision").get<std::string>()),
                          m)
                 .second)
            fail("battery_models", "duplicate id/revision");
    }
    const auto& a = e.at("assembly");
    object(a, "assembly",
           {"batteries", "passive_cells", "ports", "interfaces", "gas_network", "gas_meshes", "vent_connections"},
           {"batteries", "ports", "interfaces", "gas_network", "vent_connections"});
    const auto& n = e.at("numerics");
    object(n, "numerics", {"simulation", "batteries"}, {"simulation", "batteries"});
    object(n.at("simulation"), "numerics/simulation",
           {"duration_s", "max_dt_s", "minimum_dt_s", "step_interval_s", "output_interval_s",
            "stability_factor", "physics_modules"},
           {"duration_s", "max_dt_s", "output_interval_s"});
    if (n.at("simulation").contains("physics_modules")) {
        const auto& pm = n.at("simulation").at("physics_modules");
        object(pm, "numerics/simulation/physics_modules",
               {"joule_heating", "rc_relaxation", "peltier_entropy", "temperature_impedance",
                "soc_impedance", "charge_aging", "internal_short", "solid_runaway", "gas_combustion"});
        for (auto it = pm.begin(); it != pm.end(); ++it)
            if (!it.value().is_boolean())
                fail("numerics/simulation/physics_modules/" + it.key(), "expected boolean");
    }
    for (const auto* key : {"duration_s", "max_dt_s", "output_interval_s"})
        number(n.at("simulation").at(key), key, 1e-12, 1e15);
    if (!n.at("batteries").is_object())
        fail("numerics/batteries", "expected per-instance settings");
    const auto& c = e.at("conditions");
    object(c, "conditions", {"boundaries", "heating_protocols", "electrical_drives"},
           {"boundaries", "heating_protocols", "electrical_drives"});
    for (const auto* key : {"batteries", "ports", "interfaces", "vent_connections"})
        array(a.at(key), key);
    for (const auto* key : {"boundaries", "heating_protocols", "electrical_drives"})
        array(c.at(key), key);
    if (a.at("batteries").empty())
        fail("assembly", "at least one battery required");
    J out{{"name", e.at("name")},
          {"source", "experiment-contract-v1:" + e.at("id").get<std::string>()},
          {"simulation", n.at("simulation")},
          {"cells", J::array()},
          {"shells", J::array()},
          {"ports", a.at("ports")},
          {"interfaces", a.at("interfaces")},
          {"gas_network", a.at("gas_network")},
          {"boundaries", c.at("boundaries")},
          {"heating_protocols", c.at("heating_protocols")},
          {"primary_failures", J::array()}};
    std::set<std::string> cells;
    Instances instances;
    append_instances(a, n, models, out, cells, instances);
    validate_no_battery_overlaps(a.at("batteries"), models);
    append_intercell_radiation(out, a, n, models);
    ensure_default_gas_combustion(out);
    ensure_default_residue_oxidation(out);
    apply_electrical_drives(c, cells, out);
    connect_vents(a, instances, out);
    resolve_vent_patches(out);
    measurements(e.at("measurements"), cells);
    if (e.contains("metadata") && !e.at("metadata").is_object())
        fail("metadata", "expected object");
    out["metadata"] = e.value("metadata", J::object());
    if (out["metadata"].contains("experiment_contract"))
        fail("metadata", "experiment_contract is reserved");
    // Entire immutable source snapshot: reusable model revisions, assumptions and measurement mapping.
    // Observation records are metadata, NEVER imposed boundary conditions or ignition triggers.
    out["metadata"]["experiment_contract"] = e;
    if (!network.is_null())
        out["electrical_circuit"] = network;
    compile_gas_meshes(out, a.value("gas_meshes", J::object()));
    (void)scenario_from_json(out); // existing native topology/material parser, without CUDA or simulation
    return out;
}
} // namespace
J compile_experiment(const J& e) {
    finite_tree(e);
    if (e.is_object() && e.value("format", "") == "battery-sim.experiment" && e.contains("version") &&
        e.at("version").is_number_integer() && e.at("version") == 2) {
        auto lowered = lower_experiment_v2(e);
        J network;
        if (e.at("assembly").at("electrical_circuit").value("mode", "") == "solved_dc")
            network = compile_dc_circuit(e.at("assembly"), e.at("conditions"));
        auto out = compile_normalized(lowered, network);
        out["source"] = "experiment-contract-v2:" + e.at("id").get<std::string>();
        out["metadata"]["experiment_contract"] = e;
        return out;
    }
    return compile_normalized(e);
}
} // namespace battery
