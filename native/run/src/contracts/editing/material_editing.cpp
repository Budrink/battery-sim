#include "battery_native/contracts/experiment_editing.hpp"
#include "battery_native/contracts/experiment_contract.hpp"
#include "battery_native/scenario_document.hpp"
#include "contract_internal.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>

namespace battery {
namespace {
std::vector<double> thermal_box(const nlohmann::json& geometry) {
    auto d = geometry.at("dimensions_m").get<std::vector<double>>();
    if (geometry.at("kind") == "cylinder") {
        const double side = std::sqrt(std::acos(-1.)) * d.at(0);
        return {side, side, d.at(1)};
    }
    return d;
}

void sync_battery_instance_to_model(nlohmann::json& e, const std::string& bid,
                                    const nlohmann::json& old_model, const nlohmann::json& new_model) {
    using J = nlohmann::json;
    auto& mesh = e["numerics"]["batteries"][bid];
    const bool physical_cylinder = old_model.at("geometry").at("kind") == "cylinder" &&
                                   !mesh.contains("geometry_approximation");
    if (physical_cylinder && old_model.at("geometry") != new_model.at("geometry"))
        throw std::invalid_argument(
            "Replacing a physical cylinder mesh with different dimensions requires conservative remeshing.");

    const auto old_box = mesh.contains("geometry_approximation")
                             ? mesh.at("geometry_approximation").at("geometry").at("dimensions_m").get<std::vector<double>>()
                             : thermal_box(old_model.at("geometry"));
    const bool cylinder = new_model.at("geometry").at("kind") == "cylinder";
    const auto box = thermal_box(new_model.at("geometry"));
    if (cylinder && !physical_cylinder) {
        if (!(old_model.at("geometry") == new_model.at("geometry") && !mesh.contains("geometry_approximation")))
            mesh["geometry_approximation"] = {
                {"geometry", {{"kind", "prismatic"}, {"dimensions_m", box}}},
                {"reason", "Preset editor: equal-volume thermal prism; render uses true cylinder geometry."}};
    } else if (!cylinder) {
        mesh.erase("geometry_approximation");
        // For thin flat pouches (thickness <= 35% of width/height), refine through-plane divisions to
        // [5, 3, 3] (odd on all axes so centered safety vents never cross patch edges) to resolve
        // the inter-cell cascade thermal front accurately.
        if (new_model.at("geometry").at("kind") == "pouch" && box.size() == 3 &&
            box[0] <= 0.35 * std::max(box[1], box[2])) {
            const auto cur = mesh.at("divisions").get<std::vector<int>>();
            if (cur.size() == 3 && cur[0] == 3 && cur[1] == 3 && cur[2] == 3)
                mesh["divisions"] = {5, 3, 3};
        }
    }

    if (old_box.size() == 3 && box.size() == 3) {
        for (auto& p : e["assembly"]["ports"]) {
            if (p.at("cell_id") != bid || p.value("frame", "world") != "local")
                continue;
            int axis = -1;
            for (int k = 0; k < 3; ++k)
                if (std::abs(p.at("normal")[k].get<double>()) > 1 - 1e-9)
                    axis = k;
            if (axis < 0)
                continue;
            for (int k = 0; k < 3; ++k)
                p["centroid_m"][k] = p["centroid_m"][k].get<double>() * box[k] / old_box[k];
            const int u = (axis + 1) % 3, v = (axis + 2) % 3;
            const double su = box[u] / old_box[u], sv = box[v] / old_box[v];
            p["area_m2"] = p.at("area_m2").get<double>() * su * sv;
            if (p.contains("rectangle_m")) {
                p["rectangle_m"][0] = p["rectangle_m"][0].get<double>() * su;
                p["rectangle_m"][1] = p["rectangle_m"][1].get<double>() * sv;
            }
        }
    }

    if (!new_model.at("contents").contains("electrical"))
        mesh.erase("electrical");

    auto& net = e["assembly"]["gas_network"];
    const double specific_r = net.value("specific_r_j_per_kg_k", 287.0);
    const auto divs = mesh.at("divisions").get<std::vector<int>>();
    const int n_vols = std::max(1, divs.at(0) * divs.at(1) * divs.at(2));
    const double v_contents = box.at(0) * box.at(1) * box.at(2);
    const auto& conv = new_model.at("contents").at("conversion");
    const double mass_kg = conv.at("mass_kg").get<double>();
    const double liq_kg = conv.contains("volatile_phase")
                              ? conv.at("volatile_phase").at("initial_mass_kg").get<double>()
                              : 0.0;
    const double liq_rho = conv.contains("volatile_phase")
                               ? conv.at("volatile_phase").value("density_kg_m3", 1200.0)
                               : 1200.0;

    std::string primary_gas;
    for (const auto& b : e["assembly"]["batteries"])
        if (b.at("id") == bid)
            primary_gas = b.at("gas_compartment").get<std::string>();

    bool has_local_pores = false;
    std::map<std::string, int> pore_index_by_id;
    J seed_compartment;
    int existing_pore_count = 0;
    for (const auto& g : net["compartments"]) {
        if (g.at("id") == primary_gas)
            seed_compartment = g;
        if (g.contains("local_equilibrium") && g.at("local_equilibrium").value("cell_id", "") == bid)
            ++existing_pore_count;
    }
    if (existing_pore_count > 0 && existing_pore_count != n_vols) {
        std::set<std::string> stale_pores;
        for (const auto& g : net["compartments"])
            if (g.contains("local_equilibrium") && g.at("local_equilibrium").value("cell_id", "") == bid)
                stale_pores.insert(g.at("id").get<std::string>());
        net["compartments"].erase(
            std::remove_if(net["compartments"].begin(), net["compartments"].end(),
                           [&](const J& g) { return stale_pores.count(g.at("id").get<std::string>()) > 0; }),
            net["compartments"].end());
        if (net.contains("channels") && net["channels"].is_array()) {
            net["channels"].erase(
                std::remove_if(net["channels"].begin(), net["channels"].end(),
                               [&](const J& ch) {
                                   return ch.value("kind", "") == "internal" &&
                                          (stale_pores.count(ch.value("from", "")) > 0 ||
                                           stale_pores.count(ch.value("to", "")) > 0);
                               }),
                net["channels"].end());
        }
        existing_pore_count = 0;
    }
    for (auto& g : net["compartments"]) {
        if (g.at("id") == primary_gas)
            seed_compartment = g;
        if (g.contains("local_equilibrium") && g.at("local_equilibrium").value("cell_id", "") == bid) {
            has_local_pores = true;
            const auto& le = g.at("local_equilibrium");
            const double rd = le.value("reactant_density_kg_m3", 2300.0);
            const double eff_rd = rd > 0.0 ? rd : 2300.0;
            const int local = le.at("thermal_volume").get<int>();
            if (local < 0 || local >= n_vols) throw std::invalid_argument("Invalid local pore index for " + bid);
            const double fraction = 1.0 / n_vols;
            const double pore_v = (v_contents - mass_kg / eff_rd - (liq_kg > 0.0 ? liq_kg / liq_rho : 0.0)) * fraction;
            if (!(pore_v > 0.0))
                throw std::invalid_argument("Preset reactive + volatile inventory exceeds battery contents volume for " + bid);
            const double old_v = g.at("volume_m3").get<double>();
            const double t0 = g.at("initial_temperature_k").get<double>();
            const double rho_gas = old_v > 0.0 ? g.at("initial_mass_kg").get<double>() / old_v
                                               : 101325.0 / (specific_r * t0);
            g["volume_m3"] = pore_v;
            g["initial_mass_kg"] = rho_gas * pore_v;
            if (liq_kg > 0.0 && !(le.value("reactant_density_kg_m3", 0.0) > 0.0)) {
                g["local_equilibrium"]["reactant_density_kg_m3"] = 2300.0;
                g["local_equilibrium"]["residue_density_kg_m3"] = 2000.0;
            }
            pore_index_by_id[g.at("id").get<std::string>()] = le.at("thermal_volume").get<int>();
        }
    }

    if (!has_local_pores && (liq_kg > 0.0 || !seed_compartment.is_null() && seed_compartment.contains("local_equilibrium"))) {
        // Synthesize conforming local-equilibrium pores when upgrading a simple single-reservoir battery
        // (such as laboratory-demo.json) to a preset with explicit volatile electrolyte inventory.
        if (seed_compartment.is_null())
            throw std::invalid_argument("Missing battery gas compartment for " + bid);
        const double pore_v = (v_contents - mass_kg / 2300.0 - liq_kg / liq_rho) / n_vols;
        if (!(pore_v > 0.0))
            throw std::invalid_argument("Preset reactive + volatile inventory exceeds battery contents volume for " + bid);
        const double t0 = seed_compartment.at("initial_temperature_k").get<double>();
        const double rho_gas = 101325.0 / (specific_r * t0);
        net["compartments"].erase(
            std::remove_if(net["compartments"].begin(), net["compartments"].end(),
                           [&](const J& g) { return g.at("id") == primary_gas; }),
            net["compartments"].end());
        auto gas_id = [&](int idx) { return idx == 0 ? primary_gas : primary_gas + "-" + std::to_string(idx); };
        const double sx = box[0] / divs[0], sy = box[1] / divs[1], sz = box[2] / divs[2];
        const double cell_size[3] = {sx, sy, sz};
        for (int z = 0; z < divs[2]; ++z)
            for (int y = 0; y < divs[1]; ++y)
                for (int x = 0; x < divs[0]; ++x) {
                    const int idx = x + divs[0] * (y + divs[1] * z);
                    J g = seed_compartment;
                    g["id"] = gas_id(idx);
                    g["volume_m3"] = pore_v;
                    g["initial_mass_kg"] = rho_gas * pore_v;
                    g["local_equilibrium"] = {{"cell_id", bid},
                                              {"thermal_volume", idx},
                                              {"reactant_density_kg_m3", 2300.0},
                                              {"residue_density_kg_m3", 2000.0}};
                    if (idx == 0)
                        g["contents_id"] = bid;
                    else
                        g.erase("contents_id");
                    net["compartments"].push_back(std::move(g));
                    const int coord[3] = {x, y, z};
                    for (int axis = 0; axis < 3; ++axis) {
                        if (coord[axis] + 1 >= divs[axis])
                            continue;
                        int q[3] = {x, y, z};
                        q[axis] += 1;
                        const int j = q[0] + divs[0] * (q[1] + divs[1] * q[2]);
                        net["channels"].push_back(
                            {{"id", "pore-" + bid + "-" + std::to_string(idx) + "-" + std::to_string(j)},
                             {"kind", "internal"},
                             {"from", gas_id(idx)},
                             {"to", gas_id(j)},
                             {"area_m2", cell_size[(axis + 1) % 3] * cell_size[(axis + 2) % 3]},
                             {"mixing_length_m", cell_size[axis]},
                             {"mixing_axis", axis},
                             {"discharge_coefficient", 0.7},
                             {"opening_pressure_pa", 0.0}});
                    }
                }
    } else if (has_local_pores && net.contains("channels")) {
        const double cell_size[3] = {box[0] / divs[0], box[1] / divs[1], box[2] / divs[2]};
        for (auto& ch : net["channels"]) {
            if (ch.value("kind", "") != "internal" || !ch.contains("mixing_axis"))
                continue;
            const auto from = ch.at("from").get<std::string>();
            const auto to = ch.at("to").get<std::string>();
            if (!pore_index_by_id.contains(from) || !pore_index_by_id.contains(to))
                continue;
            const int axis = ch.at("mixing_axis").get<int>();
            if (axis >= 0 && axis < 3) {
                ch["area_m2"] = cell_size[(axis + 1) % 3] * cell_size[(axis + 2) % 3];
                ch["mixing_length_m"] = cell_size[axis];
            }
        }
    }

    if (liq_kg > 0.0) {
        const double q_chem = conv.at("volatile_phase").value("chemical_j_per_kg", 0.0);
        if (q_chem > 0.0 && !net.contains("vapor_fuel_heat_j_kg"))
            net["vapor_fuel_heat_j_kg"] = q_chem;
    }

    // Reconcile explicit vent_connections for this battery with the new model's declared vents.
    auto& routes = e["assembly"]["vent_connections"];
    std::string default_dest = "outside_domain";
    std::map<std::string, std::string> existing_dest;
    for (const auto& r : routes)
        if (r.at("battery_id") == bid) {
            default_dest = r.at("to").get<std::string>();
            existing_dest[r.at("vent_id").get<std::string>()] = default_dest;
        }
    if (existing_dest.empty()) {
        for (const auto& g : net["compartments"])
            if (!g.contains("contents_id") && !g.contains("local_equilibrium")) {
                default_dest = g.at("id").get<std::string>();
                break;
            }
    }
    routes.erase(std::remove_if(routes.begin(), routes.end(),
                                [&](const J& r) { return r.at("battery_id") == bid; }),
                 routes.end());
    std::set<std::string> used_route_ids;
    for (const auto& r : routes)
        used_route_ids.insert(r.at("id").get<std::string>());
    for (const auto& ch : net.value("channels", J::array()))
        used_route_ids.insert(ch.at("id").get<std::string>());
    for (const auto& vent : new_model.at("vents")) {
        const auto vid = vent.at("id").get<std::string>();
        const auto dest = existing_dest.contains(vid) ? existing_dest.at(vid) : default_dest;
        std::string rid = "vent-" + bid + "-" + vid;
        for (int n = 1; used_route_ids.contains(rid); ++n)
            rid = "vent-" + bid + "-" + vid + "-" + std::to_string(n);
        used_route_ids.insert(rid);
        routes.push_back({{"id", rid}, {"battery_id", bid}, {"vent_id", vid}, {"to", dest}});
    }
}
} // namespace

nlohmann::json set_pad_conductivity_preset(const nlohmann::json& source, const std::string& id,
                                           const std::string& kind) {
    if (kind != "insulation" && kind != "thermal_conductor")
        throw std::runtime_error("Unknown pad conductivity preset: " + kind);
    auto next = source;
    for (auto& object : next.at("assembly").at("passive_cells")) {
        if (object.at("id") != id)
            continue;
        // Starter insulation and the existing UPV TIM working prior, respectively.
        // These are editable defaults, not a calibrated product specification.
        const double k = kind == "insulation" ? .06 : 2.;
        object.at("thermal")["conductivity_w_per_m_k"] = {k, k, k};
        object["material_id"] = "editor-pad-" + id;
        next["metadata"]["visual_objects"][id] = kind;
        next["metadata"]["editor_changes"].push_back(
            {{"kind", "pad_conductivity_preset"},
             {"object_id", id},
             {"preset", kind},
             {"conductivity_w_per_m_k", k},
             {"assumption",
              "Editable conductivity default only; heat capacity, damage and contacts retained."}});
        if (next["provenance"]["status"] != "synthetic")
            next["provenance"]["status"] = "mixed";
        (void)compile_experiment(next);
        return next;
    }
    throw std::runtime_error("Passive pad not found: " + id);
}

nlohmann::json apply_battery_model_preset(const nlohmann::json& experiment, const nlohmann::json& preset,
                                          std::size_t model_index, const std::string& battery_id) {
    using J = nlohmann::json;
    contract_detail::finite_tree(preset);
    contract_detail::model(preset);

    auto next = upgrade_experiment(experiment);
    auto& models = next.at("battery_models");
    if (models.empty())
        throw std::invalid_argument("Experiment has no battery_models slots");
    auto& batteries = next.at("assembly").at("batteries");

    std::set<std::string> affected_batteries;
    J old_model;

    if (!battery_id.empty()) {
        auto b_it = std::find_if(batteries.begin(), batteries.end(),
                                 [&](const J& b) { return b.at("id") == battery_id; });
        if (b_it == batteries.end())
            throw std::invalid_argument("Battery instance not found: " + battery_id);
        auto src_it = std::find_if(models.begin(), models.end(), [&](const J& m) {
            return m.at("id") == b_it->at("model_id") && m.at("revision") == b_it->at("model_revision");
        });
        if (src_it == models.end())
            throw std::invalid_argument("Battery model missing for " + battery_id);
        old_model = *src_it;
        const auto old_id = old_model.at("id").get<std::string>();
        const auto old_rev = old_model.at("revision").get<std::string>();
        const auto refs = std::count_if(batteries.begin(), batteries.end(), [&](const J& b) {
            return b.at("model_id") == old_id && b.at("model_revision") == old_rev;
        });

        auto existing_preset = std::find_if(models.begin(), models.end(), [&](const J& m) {
            return m.at("id") == preset.at("id") && m.at("revision") == preset.at("revision");
        });
        if (existing_preset != models.end()) {
            *existing_preset = preset;
            if (refs == 1 &&
                (old_id != preset.at("id").get<std::string>() || old_rev != preset.at("revision").get<std::string>())) {
                models.erase(std::remove_if(models.begin(), models.end(),
                                            [&](const J& m) {
                                                return m.at("id") == old_id && m.at("revision") == old_rev;
                                            }),
                             models.end());
            }
        } else if (refs == 1) {
            *src_it = preset;
        } else {
            models.push_back(preset);
        }
        // Re-resolve b_it safely because modifying/pushing into battery_models only touches models,
        // and update model_id/model_revision cleanly via subscript/at.
        for (auto& b : batteries)
            if (b.at("id") == battery_id) {
                b["model_id"] = preset.at("id");
                b["model_revision"] = preset.at("revision");
            }
        affected_batteries.insert(battery_id);
    } else {
        if (model_index >= models.size())
            throw std::invalid_argument("Invalid battery model index");
        old_model = models.at(model_index);
        const auto old_id = old_model.at("id").get<std::string>();
        const auto old_rev = old_model.at("revision").get<std::string>();
        for (std::size_t i = 0; i < models.size(); ++i)
            if (i != model_index && models[i].at("id") == preset.at("id") &&
                models[i].at("revision") == preset.at("revision"))
                throw std::invalid_argument("Preset " + preset.at("id").get<std::string>() +
                                            " is already present in another model slot");
        models[model_index] = preset;
        for (auto& b : batteries)
            if (b.at("model_id") == old_id && b.at("model_revision") == old_rev) {
                b["model_id"] = preset.at("id");
                b["model_revision"] = preset.at("revision");
                affected_batteries.insert(b.at("id").get<std::string>());
            }
    }

    for (const auto& bid : affected_batteries)
        sync_battery_instance_to_model(next, bid, old_model, preset);

    const bool cylinder = preset.at("geometry").at("kind") == "cylinder";
    const auto mounts = next.value("metadata", J::object()).value("heater_mounts", J::object());
    for (const auto& [hid, mount] : mounts.items())
        if (affected_batteries.contains(mount.at("battery_id").get<std::string>())) {
            if (!cylinder)
                throw std::invalid_argument(
                    "Remove cylindrical heaters before applying a prismatic/pouch battery preset");
            next = set_heater_mount(next, hid, mount.at("battery_id"), mount.at("face"));
        }

    next["metadata"].erase("packed_cylinder_geometry");
    next["metadata"]["editor_changes"].push_back(
        {{"kind", "battery_model_preset"},
         {"preset_id", preset.at("id")},
         {"preset_revision", preset.at("revision")},
         {"scope", battery_id.empty() ? "model_slot" : "single_battery"},
         {"target", battery_id.empty() ? old_model.at("id") : J(battery_id)}});
    if (next["provenance"]["status"] != "synthetic")
        next["provenance"]["status"] = "mixed";

    (void)scenario_from_json(compile_experiment(next));
    return next;
}

namespace {
void bump_revision(nlohmann::json& preset, const std::string& tag) {
    // Revision IDs must stay within the contract id alphabet (no '+').
    auto rev = preset.value("revision", std::string("editor"));
    const auto mark = std::string("-") + tag;
    if (rev.find(mark) == std::string::npos)
        rev += mark;
    // Keep within id length / charset by stripping unsafe chars.
    std::string cleaned;
    for (char c : rev) {
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' ||
            c == '-')
            cleaned.push_back(c);
    }
    if (cleaned.empty())
        cleaned = std::string("editor-") + tag;
    if (cleaned.size() > 128)
        cleaned.resize(128);
    preset["revision"] = cleaned;
}
void note_layer(nlohmann::json& preset, const nlohmann::json& layer, const char* kind) {
    if (!preset.contains("provenance") || !preset["provenance"].is_object())
        preset["provenance"] = nlohmann::json::object(
            {{"status", "mixed"}, {"notes", ""}, {"sources", nlohmann::json::array()}});
    preset["provenance"]["status"] = "mixed";
    auto note = preset["provenance"].value("notes", std::string{});
    const auto component = layer.value("component", layer.value("id", std::string{"layer"}));
    note += std::string(note.empty() ? "" : " ") + "Applied " + kind + " layer " + component + ".";
    preset["provenance"]["notes"] = note;
    if (!preset["provenance"].contains("sources") || !preset["provenance"]["sources"].is_array())
        preset["provenance"]["sources"] = nlohmann::json::array();
    preset["provenance"]["sources"].push_back(component);
    // battery-sim.battery forbids a metadata object — keep layer bookkeeping on the experiment.
}
} // namespace

nlohmann::json overlay_conversion_chemistry(const nlohmann::json& battery_preset,
                                            const nlohmann::json& chemistry_layer) {
    if (battery_preset.value("format", "") != "battery-sim.battery")
        throw std::invalid_argument("Chemistry overlay requires a battery-sim.battery preset");
    if (chemistry_layer.value("layer", "") != "contents_conversion_chemistry")
        throw std::invalid_argument("Expected layer=contents_conversion_chemistry");
    if (!chemistry_layer.contains("conversion") || !chemistry_layer.at("conversion").is_object())
        throw std::invalid_argument("Chemistry layer missing conversion object");
    auto preset = battery_preset;
    // Catalog files may carry research-only keys; strip before model validation.
    preset.erase("metadata");
    if (!preset.contains("contents") || !preset["contents"].is_object())
        throw std::invalid_argument("Battery preset missing contents");
    // Replace Arrhenius/inventory conversion only; keep electrical/thermal scaffold.
    preset["contents"]["conversion"] = chemistry_layer.at("conversion");
    bump_revision(preset, "chem");
    note_layer(preset, chemistry_layer, "chemistry");
    contract_detail::model(preset);
    return preset;
}

nlohmann::json overlay_fixture_mechanical(const nlohmann::json& battery_preset,
                                          const nlohmann::json& fixture_layer) {
    if (battery_preset.value("format", "") != "battery-sim.battery")
        throw std::invalid_argument("Fixture overlay requires a battery-sim.battery preset");
    if (fixture_layer.value("layer", "") != "fixture")
        throw std::invalid_argument("Expected layer=fixture");
    auto preset = battery_preset;
    preset.erase("metadata");
    double opening = 0.0;
    double pressure_factor = 0.0;
    bool have_opening = false;
    if (fixture_layer.contains("mechanical_valve") && fixture_layer["mechanical_valve"].is_object()) {
        const auto& mv = fixture_layer["mechanical_valve"];
        if (mv.contains("opening_pressure_pa")) {
            opening = mv.at("opening_pressure_pa").get<double>();
            have_opening = true;
        }
        if (mv.contains("valve_pressure_factor"))
            pressure_factor = mv.at("valve_pressure_factor").get<double>();
    }
    if (fixture_layer.contains("fitted") && fixture_layer["fitted"].is_object()) {
        const auto& fitted = fixture_layer["fitted"];
        if (fitted.contains("opening_pressure_pa")) {
            opening = fitted.at("opening_pressure_pa").get<double>();
            have_opening = true;
        }
    }
    if (have_opening) {
        if (!preset.contains("vents") || !preset["vents"].is_array() || preset["vents"].empty())
            throw std::invalid_argument("Fixture overlay needs at least one vent on the battery preset");
        for (auto& vent : preset["vents"]) {
            auto& channel = vent["channel"];
            channel["opening_pressure_pa"] = opening;
            if (pressure_factor > 0.0 && channel.contains("damage_opening") &&
                channel["damage_opening"].contains("valve"))
                channel["damage_opening"]["valve"]["pressure_factor"] = pressure_factor;
        }
    }
    if (fixture_layer.contains("shell_from_ftrc") && fixture_layer["shell_from_ftrc"].is_object()) {
        const auto& shell_fx = fixture_layer["shell_from_ftrc"];
        if (!preset.contains("shell") || !preset["shell"].is_object())
            throw std::invalid_argument("Fixture overlay needs shell on the battery preset");
        if (shell_fx.contains("thickness_m"))
            preset["shell"]["thickness_m"] = shell_fx.at("thickness_m");
        if (shell_fx.contains("material_id"))
            preset["shell"]["material_id"] = shell_fx.at("material_id");
    }
    bump_revision(preset, "fixture");
    note_layer(preset, fixture_layer, "fixture");
    contract_detail::model(preset);
    return preset;
}

nlohmann::json apply_law_layers(const nlohmann::json& experiment, const nlohmann::json& base_preset,
                                const nlohmann::json& chemistry_layer, const nlohmann::json& fixture_layer,
                                std::size_t model_index, const std::string& battery_id) {
    using J = nlohmann::json;
    auto e = upgrade_experiment(experiment);
    J preset = base_preset;
    if (preset.is_null() || preset.empty()) {
        auto& models = e.at("battery_models");
        if (!battery_id.empty()) {
            auto b_it = std::find_if(e.at("assembly").at("batteries").begin(),
                                     e.at("assembly").at("batteries").end(),
                                     [&](const J& b) { return b.at("id") == battery_id; });
            if (b_it == e.at("assembly").at("batteries").end())
                throw std::invalid_argument("Battery instance not found: " + battery_id);
            auto m_it = std::find_if(models.begin(), models.end(), [&](const J& m) {
                return m.at("id") == b_it->at("model_id") && m.at("revision") == b_it->at("model_revision");
            });
            if (m_it == models.end())
                throw std::invalid_argument("Battery model missing for " + battery_id);
            preset = *m_it;
        } else {
            if (model_index >= models.size())
                throw std::invalid_argument("Invalid battery model index");
            preset = models.at(model_index);
        }
        if (!preset.contains("format"))
            preset["format"] = "battery-sim.battery";
        if (!preset.contains("version"))
            preset["version"] = 1;
    }
    preset.erase("metadata");
    if (!chemistry_layer.is_null() && !chemistry_layer.empty())
        preset = overlay_conversion_chemistry(preset, chemistry_layer);
    if (!fixture_layer.is_null() && !fixture_layer.empty())
        preset = overlay_fixture_mechanical(preset, fixture_layer);
    auto next = apply_battery_model_preset(e, preset, model_index, battery_id);
    if (!fixture_layer.is_null() && fixture_layer.contains("aging_states")) {
        if (!next.contains("metadata") || !next["metadata"].is_object())
            next["metadata"] = J::object();
        const auto key = battery_id.empty() ? preset.at("id").get<std::string>() : battery_id;
        next["metadata"]["fixture_aging_states"][key] = fixture_layer.at("aging_states");
        next["metadata"]["fixture_component"][key] =
            fixture_layer.value("component", fixture_layer.value("id", ""));
        next["metadata"]["editor_changes"].push_back(
            {{"kind", "law_layers"},
             {"battery_id", battery_id.empty() ? J() : J(battery_id)},
             {"chemistry", chemistry_layer.value("component", chemistry_layer.value("id", ""))},
             {"fixture", fixture_layer.value("component", fixture_layer.value("id", ""))}});
    } else if (!chemistry_layer.is_null() && !chemistry_layer.empty()) {
        if (!next.contains("metadata") || !next["metadata"].is_object())
            next["metadata"] = J::object();
        next["metadata"]["editor_changes"].push_back(
            {{"kind", "law_layers"},
             {"battery_id", battery_id.empty() ? J() : J(battery_id)},
             {"chemistry", chemistry_layer.value("component", chemistry_layer.value("id", ""))}});
    }
    return next;
}

nlohmann::json apply_aging_transfer_state(const nlohmann::json& experiment, const std::string& battery_id,
                                          const std::string& state_name) {
    return apply_aging_transfer_state(experiment, battery_id, state_name, nlohmann::json());
}

nlohmann::json apply_aging_transfer_state(const nlohmann::json& experiment, const std::string& battery_id,
                                          const std::string& state_name, const nlohmann::json& fixture_layer) {
    using J = nlohmann::json;
    auto e = upgrade_experiment(experiment);
    auto& batteries = e.at("assembly").at("batteries");
    auto b_it = std::find_if(batteries.begin(), batteries.end(),
                             [&](const J& b) { return b.at("id") == battery_id; });
    if (b_it == batteries.end())
        throw std::invalid_argument("Battery instance not found: " + battery_id);
    auto& initial = b_it->at("initial_state");
    J state = J::object({{"name", state_name}, {"f_deg", 0.0}});
    if (state_name == "Fresh" || state_name == "fresh") {
        initial["aging_fraction"] = 0.0;
        if (initial.contains("precursor_fraction"))
            initial["precursor_fraction"] = 0.0;
        state["name"] = "Fresh";
    } else {
        J states = fixture_layer.value("aging_states", J::object());
        if (states.empty() && e.contains("metadata")) {
            const auto& meta = e.at("metadata");
            if (meta.contains("fixture_aging_states")) {
                const auto& bag = meta.at("fixture_aging_states");
                if (bag.contains(battery_id))
                    states = bag.at(battery_id);
                else if (bag.contains(b_it->at("model_id").get<std::string>()))
                    states = bag.at(b_it->at("model_id").get<std::string>());
            }
        }
        if (!states.contains(state_name))
            throw std::invalid_argument("Aging state '" + state_name +
                                        "' not found on fixture (expected C1/C2 or Fresh)");
        state = states.at(state_name);
        state["name"] = state_name;
        initial["aging_fraction"] = state.value("f_deg", 0.0);
    }
    if (!e.contains("metadata") || !e["metadata"].is_object())
        e["metadata"] = J::object();
    e["metadata"]["battery_aging_transfer"][battery_id] = state;
    e["metadata"]["editor_changes"].push_back(
        {{"kind", "aging_transfer_state"}, {"battery_id", battery_id}, {"state", state["name"]}});
    if (e["provenance"]["status"] != "synthetic")
        e["provenance"]["status"] = "mixed";
    (void)compile_experiment(e);
    return e;
}
} // namespace battery
