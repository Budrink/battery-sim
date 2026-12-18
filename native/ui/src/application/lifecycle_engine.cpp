#include "battery_ui/lifecycle_engine.hpp"
#include "battery_native/contracts/enclosure_medium.hpp"
#include "battery_native/contracts/experiment_contract.hpp"
#include "battery_native/contracts/experiment_editing.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <vector>

namespace battery::ui {

void LifecycleEngine::build_3d_visual_frame(int record_index, const Scenario& scenario, const ThermalMesh& mesh,
                                            const LifecycleTestConfig& cfg, VisualFrame& out_frame) const {
    const auto& hist = solver_.history();
    const auto& cells = solver_.cells();
    if (hist.empty() || cells.empty()) return;
    const int idx = std::clamp(record_index, 0, static_cast<int>(hist.size()) - 1);
    const auto& rec = hist[idx];
    out_frame.time_s = double(rec.cycle);
    out_frame.temperature_coverage_s = 1.0;
    out_frame.device_samples = nullptr;
    out_frame.process.fracture_pixels.clear();

    if (out_frame.cells.size() != scenario.cells.size())
        out_frame.cells.resize(scenario.cells.size());
    if (out_frame.interfaces.size() != scenario.interfaces.size())
        out_frame.interfaces.resize(scenario.interfaces.size());
    if (out_frame.samples.size() != mesh.volumes.size())
        out_frame.samples.resize(mesh.volumes.size(), {298.15f, 0.f, 0.f, 0.f});
    out_frame.process.channels.assign(scenario.gas_channels.size(), GasChannelState{});

    const float t_fluid_in_k = 273.15f + rec.t_fluid_in_c;
    const float t_fluid_out_k = 273.15f + rec.t_fluid_out_c;
    const float t_wall_k = 0.5f * (t_fluid_in_k + t_fluid_out_k);

    std::vector<int> obj_to_bat(scenario.cells.size(), -1);
    for (std::size_t i = 0; i < cells.size(); ++i)
        if (cells[i].scenario_index >= 0 && cells[i].scenario_index < int(obj_to_bat.size()))
            obj_to_bat[cells[i].scenario_index] = static_cast<int>(i);

    const double x_min = solver_.x_min();
    const double x_max = solver_.x_max();

    for (std::size_t obj = 0; obj < scenario.cells.size(); ++obj) {
        const auto& sc = scenario.cells[obj];
        const int begin = mesh.object_offsets[obj], end = mesh.object_offsets[obj + 1];
        float base_t_k = t_wall_k;
        float dmg = 0.f;
        int bat_i = obj_to_bat[obj];
        bool is_shell = false;
        if (bat_i < 0 && !sc.shell_contents_id.empty()) {
            for (std::size_t bi = 0; bi < cells.size(); ++bi)
                if (cells[bi].id == sc.shell_contents_id) {
                    bat_i = static_cast<int>(bi);
                    is_shell = true;
                    break;
                }
        }
        if (bat_i >= 0 && bat_i < int(rec.cell_temps_c.size())) {
            const float cell_t_k = 273.15f + rec.cell_temps_c[bat_i];
            const float local_fluid_k =
                t_fluid_in_k + float(cells[bat_i].flow_pos) * (t_fluid_out_k - t_fluid_in_k);
            base_t_k = is_shell ? (0.72f * cell_t_k + 0.28f * local_fluid_k) : cell_t_k;
            dmg = std::clamp((100.f - rec.cell_soh[bat_i]) / 100.f, 0.f, 0.9f);
            out_frame.cells[obj].temperature_k = base_t_k;
            out_frame.cells[obj].max_temperature_k = base_t_k;
            out_frame.cells[obj].min_temperature_k = local_fluid_k;
            out_frame.cells[obj].max_damage = dmg;
            out_frame.cells[obj].mode = (rec.runaway_triggered && bat_i == solver_.trigger_cell_index())
                                            ? CellMode::Runaway
                                            : CellMode::Healthy;
        } else {
            const float fx = float(std::clamp((sc.position_m.x - x_min) / std::max(1e-4, x_max - x_min), 0., 1.));
            base_t_k = t_fluid_in_k + fx * (t_fluid_out_k - t_fluid_in_k);
            out_frame.cells[obj].temperature_k = base_t_k;
            out_frame.cells[obj].max_temperature_k = base_t_k;
            out_frame.cells[obj].min_temperature_k = base_t_k;
            out_frame.cells[obj].mode = CellMode::Healthy;
        }

        const double half_x = !sc.dimensions_m.empty() ? std::max(1e-4, 0.5 * sc.dimensions_m[0]) : 0.02;
        const double half_y = sc.dimensions_m.size() >= 2 ? std::max(1e-4, 0.5 * sc.dimensions_m[1]) : 0.02;
        const double half_z = sc.dimensions_m.size() >= 3 ? std::max(1e-4, 0.5 * sc.dimensions_m[2]) : 0.05;
        const bool fault_hot = (cfg.busbar_fault_enabled && bat_i == cfg.busbar_fault_cell);
        for (int v = begin; v < end; ++v) {
            const auto& lc = mesh.volumes[v].local_center_m;
            const float rx = float(std::clamp(std::abs(lc.x) / half_x, 0., 1.));
            const float ry = float(std::clamp(std::abs(lc.y) / half_y, 0., 1.));
            const float rz = float(std::clamp(lc.z / half_z, -1., 1.));
            float dt_local = 0.f;
            if (bat_i >= 0 && !is_shell) {
                const float r2 = 0.5f * (rx * rx + ry * ry);
                dt_local = (1.f - r2) * std::max(1.2f, 0.08f * (base_t_k - t_fluid_in_k));
                dt_local += (0.5f * (rz + 1.f)) * (fault_hot ? 14.f : 1.5f);
            } else if (is_shell && fault_hot) {
                dt_local += (0.5f * (rz + 1.f)) * 11.f;
            }
            out_frame.samples[v] = {base_t_k + dt_local, dmg, 0.f, 0.f};
        }
    }

    if (out_frame.process.gas.size() != scenario.gas_compartments.size())
        out_frame.process.gas.resize(scenario.gas_compartments.size());
    for (std::size_t g = 0; g < scenario.gas_compartments.size(); ++g) {
        const auto& gc = scenario.gas_compartments[g];
        auto& gs = out_frame.process.gas[g];
        gs.free_volume_m3 = gc.volume_m3;
        gs.mass_kg = gc.initial_mass_kg;
        if (gc.owner_cell >= 0 && gc.owner_cell < int(out_frame.cells.size())) {
            gs.temperature_k = out_frame.cells[gc.owner_cell].temperature_k;
        } else {
            const float fx = float(g) / float(std::max<std::size_t>(1, scenario.gas_compartments.size()));
            gs.temperature_k = t_fluid_in_k + fx * (t_fluid_out_k - t_fluid_in_k);
        }
        gs.pressure_pa = gs.mass_kg * scenario.gas_model.specific_r_j_per_kg_k * gs.temperature_k /
                         std::max(1e-9, gc.volume_m3);
    }
}

nlohmann::json LifecycleEngine::build_3d_escalation_document(const nlohmann::json& base_doc, int record_index,
                                                             const LifecycleTestConfig& cfg,
                                                             const std::string& source_path) const {
    const auto& hist = solver_.history();
    const auto& cells = solver_.cells();
    if (hist.empty() || cells.empty()) return base_doc;
    const int idx = std::clamp(record_index, 0, static_cast<int>(hist.size()) - 1);
    const auto& rec = hist[idx];

    const int culprit = (solver_.trigger_cell_index() >= 0 && solver_.trigger_cell_index() < int(cells.size()))
                            ? solver_.trigger_cell_index()
                            : rec.hottest_cell;
    const std::string target_id =
        (culprit >= 0 && culprit < int(cells.size())) ? cells[culprit].id : std::string{};
    const double t_cavity_k = std::clamp(273.15 + double(0.5f * (rec.t_fluid_in_c + rec.t_fluid_out_c)), 260., 420.);

    struct TargetCellState {
        std::string id;
        double temp_k = 301.15;
        double age = 0.;
        double precursor = 0.;
        double short_hazard_ratio = 0.;
    };
    std::vector<TargetCellState> targets;
    targets.reserve(cells.size());
    for (std::size_t i = 0; i < cells.size(); ++i) {
        const double t_k = std::clamp(273.15 + double(rec.cell_temps_c[i]), 260., 560.);
        const double age = std::clamp(1.0 - double(rec.cell_soh[i]) * 0.01, 0., 0.8);
        const double precursor = std::clamp(age, 0., 0.75);
        double hazard_ratio = (i < rec.cell_hazard_ratio.size())
                                  ? std::clamp(double(rec.cell_hazard_ratio[i]), 0., 1.)
                                  : 0.;
        if (rec.runaway_triggered && cells[i].id == target_id &&
            (solver_.trigger_reason() == "lithium_plating_short" || solver_.trigger_reason() == "internal_short")) {
            hazard_ratio = 1.0;
        }
        targets.push_back({cells[i].id, t_k, age, precursor, hazard_ratio});
    }
    auto find_target = [&](const std::string& id) -> const TargetCellState* {
        for (const auto& t : targets)
            if (t.id == id) return &t;
        return nullptr;
    };

    nlohmann::json raw_exp;
    if (base_doc.value("format", "") == "battery-sim.experiment") {
        raw_exp = base_doc;
    } else if (!source_path.empty()) {
        std::ifstream in(source_path);
        if (in) {
            try {
                nlohmann::json parsed;
                in >> parsed;
                if (parsed.value("format", "") == "battery-sim.experiment")
                    raw_exp = std::move(parsed);
            } catch (...) {
            }
        }
    }

    const std::uint64_t seed_nonce = solver_.active_seed();
    if (!raw_exp.is_null() && raw_exp.contains("assembly") && raw_exp["assembly"].contains("batteries")) {
        if (seed_nonce != 0 && raw_exp.contains("battery_models") && raw_exp["battery_models"].is_array()) {
            for (auto& bm : raw_exp["battery_models"]) {
                if (bm.contains("contents") && bm["contents"].contains("conversion") &&
                    bm["contents"]["conversion"].contains("internal_short") &&
                    bm["contents"]["conversion"]["internal_short"].is_object()) {
                    const auto base_seed =
                        bm["contents"]["conversion"]["internal_short"].value("seed", std::uint64_t{20261116ULL});
                    bm["contents"]["conversion"]["internal_short"]["seed"] = base_seed ^ seed_nonce;
                }
            }
        }
        // Sync 3D CUDA enclosure medium with active lifecycle fluid state (e.g. Air when drained vs Dielectric Liquid)
        const std::string cid = primary_enclosure_id(raw_exp);
        if (!cid.empty()) {
            try {
                CavityMediumSpec med = cfg.use_custom_medium
                                           ? cfg.medium_spec
                                           : cavity_medium_preset(
                                                 cfg.fluid == FluidPreset::AirOnly           ? "air"
                                                 : cfg.fluid == FluidPreset::SiliconeOil     ? "silicone_oil"
                                                 : cfg.fluid == FluidPreset::DielectricEster ? "dielectric_ester"
                                                 : cfg.fluid == FluidPreset::Fluoroketone    ? "fluoroketone"
                                                                                             : "synthetic_pao");
                med.initial_temperature_k = t_cavity_k;
                raw_exp = set_enclosure_medium(raw_exp, cid, cavity_medium_to_json(med));
                if (!med.is_liquid()) {
                    auto circ = parse_enclosure_circulation(raw_exp, cid);
                    circ.mode = "passive";
                    circ.flow_rate_l_min = 0.0;
                    raw_exp = set_enclosure_circulation(raw_exp, cid, circulation_to_json(circ));
                }
            } catch (...) {
            }
        }
        for (auto& b : raw_exp["assembly"]["batteries"]) {
            const auto* t = find_target(b.value("id", ""));
            if (!t) continue;
            const double orig_charged = b["initial_state"].value("charged_fraction", 0.9);
            const double new_charged = std::clamp(orig_charged, 0., std::max(0., 0.96 - t->precursor));
            b["initial_state"]["temperature_k"] = t->temp_k;
            b["initial_state"]["shell_temperature_k"] = t->temp_k;
            b["initial_state"]["aging_fraction"] = t->age;
            b["initial_state"]["precursor_fraction"] = t->precursor;
            b["initial_state"]["charged_fraction"] = new_charged;
            if (t->short_hazard_ratio > 0.)
                b["initial_state"]["short_hazard_ratio"] = t->short_hazard_ratio;
            else
                b["initial_state"].erase("short_hazard_ratio");
        }
        if (raw_exp["assembly"].contains("gas_network") &&
            raw_exp["assembly"]["gas_network"].contains("compartments")) {
            for (auto& comp : raw_exp["assembly"]["gas_network"]["compartments"]) {
                double target_t_k = t_cavity_k;
                std::string owner_bid;
                if (comp.contains("local_equilibrium") && comp["local_equilibrium"].is_object())
                    owner_bid = comp["local_equilibrium"].value("cell_id", "");
                else if (comp.contains("contents_id"))
                    owner_bid = comp.value("contents_id", "");
                if (const auto* t = find_target(owner_bid))
                    target_t_k = t->temp_k;
                const double old_t = comp.value("initial_temperature_k", 298.15);
                comp["initial_temperature_k"] = target_t_k;
                if (comp.contains("initial_mass_kg") && old_t > 0. && target_t_k > 0.)
                    comp["initial_mass_kg"] = comp["initial_mass_kg"].get<double>() * (old_t / target_t_k);
            }
        }
        if (!target_id.empty()) {
            const bool has_heater = raw_exp.contains("conditions") &&
                                    raw_exp["conditions"].contains("heating_protocols") &&
                                    !raw_exp["conditions"]["heating_protocols"].empty();
            if (!has_heater) {
                // Scale escalation heater cleanly to cell thermal mass (~180 W for 18650, ~4500 W for 314 Ah prismatic)
                const double c_j_k = !cells.empty() ? cells.front().capacity_j_k : 100.0;
                const double heater_w = (c_j_k > 1000.0) ? 4500.0 : 180.0;
                const std::string face = (c_j_k > 1000.0) ? "+z" : "wrap";
                try {
                    raw_exp = add_external_heater(raw_exp, target_id, face, heater_w, 600.0, 2.0, false, 0.0,
                                                  773.15, 8.0, true);
                } catch (...) {
                }
            }
        }
        // BMS opens external charger contactor upon 3D thermal escalation (no continuous charger feed into runaway)
        if (raw_exp.contains("conditions") && raw_exp["conditions"].is_object()) {
            auto& cond = raw_exp["conditions"];
            bool has_vsrc = false;
            if (cond.contains("source_drives") && cond["source_drives"].is_array()) {
                for (const auto& d : cond["source_drives"])
                    if (d.contains("voltage_v") || d.contains("voltage_profile_v")) has_vsrc = true;
                if (has_vsrc) {
                    cond["source_drives"] = nlohmann::json::array();
                    if (raw_exp["assembly"].contains("electrical_circuit"))
                        raw_exp["assembly"]["electrical_circuit"] = {
                            {"mode", "unmapped_drives"}, {"nodes", nlohmann::json::array()}, {"branches", nlohmann::json::array()}};
                } else {
                    for (auto& d : cond["source_drives"]) {
                        if (d.contains("current_a")) d["current_a"] = 0.0;
                        d.erase("current_profile_a");
                    }
                }
            }
            if (cond.contains("electrical_drives") && cond["electrical_drives"].is_array()) {
                for (auto& d : cond["electrical_drives"]) {
                    if (d.contains("current_a")) d["current_a"] = 0.0;
                    d.erase("current_profile_a");
                }
            }
        }
        if (raw_exp.contains("numerics") && raw_exp["numerics"].contains("simulation"))
            raw_exp["numerics"]["simulation"]["duration_s"] = 600.0;
        (void)cfg;
        return compile_experiment(raw_exp);
    }

    auto doc = base_doc;
    if (doc.contains("cells") && doc["cells"].is_array()) {
        for (auto& cell : doc["cells"]) {
            const std::string cid = cell.value("id", "");
            const std::string owner_id = cell.value("shell_contents_id", "");
            const auto* t = find_target(cid);
            if (!t && !owner_id.empty()) t = find_target(owner_id);
            if (!t) continue;
            cell["initial_temperature_k"] = t->temp_k;
            if (cell.value("is_battery", false)) {
                cell["aging_fraction"] = t->age;
                if (cell.contains("conversion") && cell["conversion"].is_object()) {
                    const double orig_charged = cell["conversion"].value("initial_charged_fraction", 0.9);
                    const double new_charged = std::clamp(orig_charged, 0., std::max(0., 0.96 - t->precursor));
                    cell["conversion"]["initial_precursor_fraction"] = t->precursor;
                    cell["conversion"]["initial_charged_fraction"] = new_charged;
                    if (t->short_hazard_ratio > 0.)
                        cell["conversion"]["initial_short_hazard_ratio"] = t->short_hazard_ratio;
                    else
                        cell["conversion"].erase("initial_short_hazard_ratio");
                }
            }
        }
    }
    if (doc.contains("gas_compartments") && doc["gas_compartments"].is_array()) {
        for (auto& comp : doc["gas_compartments"]) {
            double target_t_k = t_cavity_k;
            std::string owner_bid;
            if (comp.contains("local_equilibrium") && comp["local_equilibrium"].is_object())
                owner_bid = comp["local_equilibrium"].value("cell_id", "");
            else if (comp.contains("owner_cell") && comp["owner_cell"].is_string())
                owner_bid = comp["owner_cell"].get<std::string>();
            if (const auto* t = find_target(owner_bid))
                target_t_k = t->temp_k;
            const double old_t = comp.value("initial_temperature_k", 298.15);
            comp["initial_temperature_k"] = target_t_k;
            if (comp.contains("initial_mass_kg") && old_t > 0. && target_t_k > 0.)
                comp["initial_mass_kg"] = comp["initial_mass_kg"].get<double>() * (old_t / target_t_k);
        }
    }
    if (doc.contains("simulation") && doc["simulation"].is_object())
        doc["simulation"]["duration_s"] = 1200.0;
    (void)cfg;
    return doc;
}

} // namespace battery::ui
