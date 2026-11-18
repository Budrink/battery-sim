// Explicit, offline migration. Never changes the source contract or fits a
// material parameter. External gas routing is retained as a coarse hypothesis.
#include "battery_native/contracts/experiment_contract.hpp"
#include "battery_native/scenario_document.hpp"
#include "battery_native/geometry/control_volume_geometry.hpp"
#include "battery_native/thermal/thermal_mesh.hpp"
#include <nlohmann/json.hpp>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <map>
#include <set>
#include <cmath>
using J = nlohmann::json;
using namespace battery;
namespace {
const CellConfig& cell(const Scenario& s, const std::string& id) {
    for (const auto& c : s.cells)
        if (c.id == id)
            return c;
    throw std::runtime_error("Missing cell " + id);
}
const PortConfig& port(const Scenario& s, const std::string& id) {
    for (const auto& p : s.ports)
        if (p.id == id)
            return p;
    throw std::runtime_error("Missing port " + id);
}
void scale_law(J& law, double scale) {
    for (const char* k : {"background_conductance_w_per_k", "active_conductance_w_per_k",
                          "destroyed_background_conductance_w_per_k", "destroyed_active_conductance_w_per_k"})
        if (law.contains(k))
            law[k] = law[k].get<double>() * scale;
}
int nearest_old_tile(const CellConfig& old, const ThermalMesh& mesh, int object, const geometry::Face& f) {
    const int axis = old.id.back() - 'x', u = (axis + 1) % 3, v = (axis + 2) % 3;
    const double p[]{f.center.x, f.center.y, f.center.z};
    int best = -1;
    double distance = 1e100;
    for (int i = mesh.object_offsets[object]; i < mesh.object_offsets[object + 1]; ++i) {
        const auto& t = mesh.volumes[i];
        const double q[]{t.local_center_m.x, t.local_center_m.y, t.local_center_m.z};
        const double d = std::pow(p[u] - q[u], 2) + std::pow(p[v] - q[v], 2);
        if (d < distance) {
            distance = d;
            best = i - mesh.object_offsets[object];
        }
    }
    return best;
}
// Same oriented surface at two resolutions. The contact intersection routine
// expects opposing normals, so reverse only the temporary source normal.
std::map<int, double> surface_weights(const CellConfig& old, const CellConfig& next,
                                      const geometry::Face& face) {
    std::map<int, double> weights;
    double sum = 0.;
    for (auto f : old.control_volumes->faces) {
        if (f.b >= 0 || f.boundary != face.boundary) continue;
        f.normal = {-f.normal.x, -f.normal.y, -f.normal.z};
        const double area = geometry::cylindrical_face_overlap(f, old.position_m, face, next.position_m);
        if (area > 1e-18) { weights[f.a] += area / face.area_m2; sum += area; }
    }
    if (std::abs(sum / face.area_m2 - 1.) > 1e-9)
        throw std::runtime_error("Surface remapping loses area: " + old.id);
    return weights;
}
J route_law(J route) {
    for (const char* k : {"id", "from", "shell_thermal_volume"}) route.erase(k);
    return route;
}
std::map<std::string, double> invariants(const Scenario& s, const ThermalMesh& mesh) {
    std::map<std::string, double> out;
    for (const auto& c : s.cells) {
        out["capacity/" + c.id] = c.heat_capacity_j_per_k;
        if (c.control_volumes)
            for (const auto& v : c.control_volumes->volumes) out["solid-volume/" + c.id] += v.measure_m3;
    }
    for (const auto& p : s.ports) out["port-area/" + p.id] = p.area_m2;
    for (const auto& g : s.gas_compartments) {
        const std::string group = g.thermal_cell >= 0 ? s.cells[g.thermal_cell].id : g.id;
        out["gas-volume/" + group] += g.volume_m3;
        out["gas-mass/" + group] += g.initial_mass_kg;
        out["gas-chemical/" + group] += g.initial_chemical_j;
        out["gas-oxygen/" + group] += g.initial_mass_kg * g.initial_oxidizer_mass_fraction;
    }
    for (const auto& p : mesh.gas_patches) {
        if (p.channel >= 0) continue;
        const auto group = s.cells[mesh.volumes[p.volume].object].id + "/" + s.gas_compartments[p.compartment].id;
        out["gas-contact-area/" + group] += p.surface_area_m2;
        out["gas-contact-conductance/" + group] += p.conductance_w_per_k;
    }
    for (const auto& ch : s.gas_channels)
        if (ch.rupture) out["aperture-area/" + ch.port_id] += gas_channel_area(s, ch);
    return out;
}
} // namespace
int main(int argc, char** argv) {
    try {
        if (argc != 3 && argc != 4)
            throw std::runtime_error("Usage: battery_sim_cylinder_remesh SOURCE_CONTRACT NEW_CONTRACT [ANGULAR]");
        const int angular = argc == 4 ? std::stoi(argv[3]) : 16;
        if (angular < 8 || angular > 256 || angular % 4)
            throw std::runtime_error("Angular count must be a multiple of four, in [8,256]");
        if (std::filesystem::exists(argv[2]))
            throw std::runtime_error("Refusing to overwrite an existing contract");
        J e;
        std::ifstream(argv[1]) >> e;
        const auto old_document = compile_experiment(e);
        const auto old = scenario_from_json(old_document);
        const auto old_mesh = build_thermal_mesh(old);
        auto bare = old_document;
        std::set<std::string> converted;
        for (const auto& instance : e["assembly"]["batteries"])
            for (const auto& model : e["battery_models"])
                if (model["id"] == instance["model_id"] && model["revision"] == instance["model_revision"] &&
                    model["geometry"]["kind"] == "cylinder") {
                    const auto id = instance["id"].get<std::string>();
                    converted.insert(id);
                    auto& n = e["numerics"]["batteries"][id];
                    n.erase("geometry_approximation");
                    n.erase("shell_surface_divisions");
                    n["divisions"] = {2, angular, 2};
                    for (auto& c : bare["cells"])
                        if (c["id"] == id) {
                            c["geometry"] = model["geometry"];
                            c["thermal"]["divisions"] = {2, angular, 2};
                        }
                    for (auto& s : bare["shells"])
                        if (s["contents_id"] == id)
                            s.erase("surface_divisions");
                }
        if (converted.empty())
            throw std::runtime_error("No cylinders found");
        const auto curved = scenario_from_json(bare);
        const auto& gas = e["assembly"]["gas_network"];
        J volumes = J::array(), channels = J::array(), contacts = J::array();
        std::map<std::string, std::string> pore_owner;
        std::map<std::string, std::vector<J>> pores;
        for (const auto& g : gas.at("compartments")) {
            const auto owner = g.value("local_equilibrium", J::object()).value("cell_id", "");
            if (converted.contains(owner)) {
                pores[owner].push_back(g);
                pore_owner[g.at("id")] = owner;
            } else
                volumes.push_back(g);
        }
        std::map<std::string, std::vector<J>> old_pore_edges, old_vents, old_contacts;
        for (const auto& ch : gas.at("channels")) {
            const auto from = ch.at("from").get<std::string>(), to = ch.value("to", "");
            const auto p = ch.value("port_id", "");
            if (pore_owner.contains(from) && pore_owner.contains(to) &&
                pore_owner.at(from) == pore_owner.at(to))
                old_pore_edges[pore_owner.at(from)].push_back(ch);
            else if (pore_owner.contains(from) && !p.empty())
                old_vents[p].push_back(ch);
            else if (pore_owner.contains(from) || pore_owner.contains(to))
                throw std::runtime_error("Unmapped pore route " + ch.at("id").get<std::string>());
            else
                channels.push_back(ch);
        }
        for (const auto& contact : gas.at("thermal_contacts")) {
            const auto id = contact.at("port_id").get<std::string>();
            const auto& p = port(old, id);
            if (converted.contains(old.cells[p.cell_index].shell_contents_id))
                old_contacts[id].push_back(contact);
            else
                contacts.push_back(contact);
        }
        for (const auto& id : converted) {
            const auto& c = cell(curved, id);
            const auto& cv = *c.control_volumes;
            const auto& source = pores.at(id);
            double mass = 0, void_volume = 0, chemical = 0, total = 0;
            for (const auto& p : source) {
                if (p.at("initial_temperature_k") != source[0].at("initial_temperature_k") ||
                    p.value("initial_oxidizer_mass_fraction", 0.) !=
                        source[0].value("initial_oxidizer_mass_fraction", 0.))
                    throw std::runtime_error(
                        "Nonuniform initial pore state needs conservative spatial projection");
                mass += p.at("initial_mass_kg").get<double>();
                void_volume += p.at("volume_m3").get<double>();
                chemical += p.value("initial_chemical_j", 0.);
            }
            for (const auto& v : cv.volumes)
                total += v.measure_m3;
            const auto gid = [&](int local) { return "inside-" + id + "-" + std::to_string(local); };
            for (int i = 0; i < int(cv.volumes.size()); ++i) {
                auto p = source[0];
                const double fraction = cv.volumes[i].measure_m3 / total;
                p["id"] = gid(i);
                p["initial_mass_kg"] = mass * fraction;
                p["volume_m3"] = void_volume * fraction;
                p["initial_chemical_j"] = chemical * fraction;
                p["local_equilibrium"]["thermal_volume"] = i;
                if (i != 0)
                    p.erase("contents_id");
                volumes.push_back(p);
            }
            // Retain the inferred pore open fraction, not the old numerical area.
            // x/y become radial/tangential; z keeps the axial permeability.
            double fraction[3]{}, count[3]{};
            double minimum_fraction[3]{1e100, 1e100, 1e100}, maximum_fraction[3]{};
            J pore_prototype[3];
            const auto& old_c = cell(old, id);
            const auto n = old_c.thermal_divisions;
            std::map<std::string, int> old_pore_indices;
            for (const auto& p : source)
                old_pore_indices[p.at("id")] = p.at("local_equilibrium").at("thermal_volume");
            for (const auto& ch : old_pore_edges.at(id)) {
                const int axis = ch.at("mixing_axis");
                double area = 0.;
                if (old_c.control_volumes) {
                    const int a = old_pore_indices.at(ch.at("from")), b = old_pore_indices.at(ch.at("to"));
                    for (const auto& f : old_c.control_volumes->faces)
                        if ((f.a == a && f.b == b) || (f.a == b && f.b == a)) area += f.area_m2;
                } else {
                    area = old_c.dimensions_m[(axis + 1) % 3] / n[(axis + 1) % 3] *
                           old_c.dimensions_m[(axis + 2) % 3] / n[(axis + 2) % 3];
                }
                if (!(area > 0.)) throw std::runtime_error("Missing old pore face");
                const double open_fraction = ch.at("area_m2").get<double>() / area;
                minimum_fraction[axis] = std::min(minimum_fraction[axis], open_fraction);
                maximum_fraction[axis] = std::max(maximum_fraction[axis], open_fraction);
                auto law = ch;
                for (const char* k : {"id", "from", "to", "area_m2", "mixing_length_m"}) law.erase(k);
                if (old_c.control_volumes && !pore_prototype[axis].is_null() && pore_prototype[axis] != law)
                    throw std::runtime_error("Nonuniform pore law requires spatial remapping: " + id);
                pore_prototype[axis] = law;
                fraction[axis] += open_fraction;
                count[axis]++;
            }
            for (int axis = 0; axis < 3; ++axis)
                if (count[axis])
                    fraction[axis] /= count[axis];
            if (old_c.control_volumes)
                for (int axis = 0; axis < 3; ++axis)
                    if (maximum_fraction[axis] - minimum_fraction[axis] > 1e-9 * maximum_fraction[axis])
                        throw std::runtime_error("Nonuniform pore permeability requires spatial remapping: " + id);
            const double transverse = (fraction[0] * bool(count[0]) + fraction[1] * bool(count[1])) /
                                      std::max(1., bool(count[0]) + double(bool(count[1])));
            if (!old_c.control_volumes) fraction[0] = fraction[1] = transverse;
            for (const auto& f : cv.faces)
                if (f.b >= 0) {
                    auto ch = old_c.control_volumes ? pore_prototype[f.material_axis] : old_pore_edges.at(id).front();
                    if (ch.is_null()) throw std::runtime_error("Missing permeability axis in source: " + id);
                    ch["id"] = "pore-" + id + "-" + std::to_string(f.a) + "-" + std::to_string(f.b);
                    ch["from"] = gid(f.a);
                    ch["to"] = gid(f.b);
                    ch["area_m2"] = f.area_m2 * fraction[f.material_axis];
                    ch["mixing_axis"] = f.material_axis;
                    ch["mixing_length_m"] = f.distance_a_m + f.distance_b_m;
                    channels.push_back(ch);
                }
            for (const auto& shell : curved.cells)
                if (shell.shell_contents_id == id) {
                    const auto& old_shell = cell(old, shell.id);
                    const int old_object = &old_shell - old.cells.data();
                    const auto pid = shell.id + ":outer";
                    const auto& old_port = port(old, pid);
                    for (const auto& f : shell.control_volumes->faces) {
                        if (f.b >= 0 || f.boundary != old_port.surface)
                            continue;
                        const auto weights = old_shell.control_volumes
                            ? surface_weights(old_shell, shell, f)
                            : std::map<int, double>{{nearest_old_tile(old_shell, old_mesh, old_object, f), 1.}};
                        // Connectivity is normalized to the WHOLE port; thermal_mesh
                        // applies the patch/port fraction afterwards. Scaling by tile
                        // area here would incorrectly apply refinement a second time.
                        const double ratio = port(curved, pid).area_m2 / old_port.area_m2;
                        std::map<std::string, std::pair<J, double>> merged_contacts;
                        for (const auto& contact : old_contacts[pid])
                            if (weights.contains(contact.value("thermal_volume", -1))) {
                                auto x = contact;
                                x["thermal_volume"] = f.a;
                                const double previous_fraction = x.value("surface_fraction", 1.);
                                x.erase("surface_fraction");
                                auto& entry = merged_contacts[x.dump()];
                                entry.first = x;
                                entry.second += previous_fraction * weights.at(contact.at("thermal_volume"));
                            }
                        for (auto& [key, entry] : merged_contacts) {
                            scale_law(entry.first["connectivity"], ratio);
                            entry.first["surface_fraction"] = std::min(1., entry.second);
                            contacts.push_back(entry.first);
                        }
                        if (!old_vents.contains(pid))
                            continue;
                        const auto& routes = old_vents[pid];
                        J ch;
                        for (const auto& [local, weight] : weights) {
                            auto source_route = std::find_if(routes.begin(), routes.end(), [&](const auto& r) {
                                return r.value("shell_thermal_volume", -1) == local;
                            });
                            if (source_route == routes.end()) throw std::runtime_error("Incomplete old rupture face");
                            if (!ch.is_null() && route_law(ch) != route_law(*source_route))
                                throw std::runtime_error("Coarse patch crosses different gas routes/laws: " + pid);
                            ch = *source_route;
                        }
                        ch["id"] = pid + ":rupture:" + std::to_string(f.a);
                        ch["shell_thermal_volume"] = f.a;
                        ch["area_m2"] = 0.;
                        // Recover the complete valve once, then intersect it with every
                        // sector in the native geometry. Existing example is centred.
                        for (const auto& route : routes)
                            if (route.at("damage_opening").contains("valve")) {
                                auto valve = route.at("damage_opening").at("valve");
                                if (valve.at("center_m") != J::array({0., 0.}))
                                    throw std::runtime_error("Only centred valve migration is supported");
                                ch["damage_opening"]["valve"] = valve;
                            }
                        int pore = -1;
                        double largest = 0;
                        for (const auto& inner : shell.control_volumes->faces)
                            if (inner.a == f.a && inner.b < 0 && inner.material_axis == f.material_axis &&
                                inner.boundary != f.boundary)
                                for (const auto& cf : cv.faces)
                                    if (cf.b < 0) {
                                        const double area = geometry::cylindrical_face_overlap(
                                            inner, shell.position_m, cf, c.position_m);
                                        if (area > largest) {
                                            largest = area;
                                            pore = cf.a;
                                        }
                                    }
                        if (pore < 0)
                            throw std::runtime_error("No material behind cylinder aperture");
                        ch["from"] = gid(pore);
                        channels.push_back(ch);
                    }
                }
        }
        auto& result = e["assembly"]["gas_network"];
        result["compartments"] = volumes;
        result["channels"] = channels;
        result["thermal_contacts"] = contacts;
        e["id"] = e.at("id").get<std::string>() + "-angular-" + std::to_string(angular);
        e["name"] = "FSRI30 / physical cylindrical mesh / stochastic rupture (uncalibrated)";
        e["metadata"]["calibration_status"] = "uncalibrated after cylindrical geometry conversion";
        e["metadata"]["cylindrical_remesh"] = {
            {"source", argv[1]},
            {"divisions", {2, angular, 2}},
            {"external_routes", "Native source: conservative surface overlaps; reject merging different rupture routes. Proxy source: nearest old face tile. Chamber topology unchanged; not CFD."},
            {"thermal_contacts", "Same per-area laws; actual curved areas. No chemistry or heater fitting."}};
        const auto final_document = compile_experiment(e);
        const auto scene = scenario_from_json(final_document);
        const auto mesh = build_thermal_mesh(scene);
        bool native = true;
        for (const auto& id : converted) native &= bool(cell(old, id).control_volumes);
        if (native) {
            const auto before = invariants(old, old_mesh), after = invariants(scene, mesh);
            double maximum = 0.;
            if (before.size() != after.size()) throw std::runtime_error("Remesh changes physical route inventory");
            for (const auto& [key, a] : before) {
                if (!after.contains(key)) throw std::runtime_error("Remesh lost " + key);
                const double b = after.at(key);
                const double error = std::abs(a - b) / std::max({1e-30, std::abs(a), std::abs(b)});
                if (error > 1e-9) throw std::runtime_error("Remesh changed invariant: " + key + " relative=" + std::to_string(error));
                maximum = std::max(maximum, error);
            }
            e["metadata"]["cylindrical_remesh"]["invariants"] = {
                {"checked", before.size()}, {"maximum_relative_error", maximum},
                {"scope", "solid volume/capacity, port area, gas inventory, gas-solid area and reference conductance by exterior volume, full rupture area"}};
        }
        std::ofstream output(argv[2]);
        if (!output)
            throw std::runtime_error("Cannot create destination");
        output << e.dump(2) << '\n';
        std::cout << "Cylinders=" << converted.size() << " thermal volumes=" << mesh.volumes.size()
                  << " gas volumes=" << scene.gas_compartments.size() << " output=" << argv[2] << '\n';
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
