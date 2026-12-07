#include "editor/editor_internal.hpp"
#include "shared/form_fields.hpp"
#include "battery_native/contracts/experiment_editing.hpp"
#include "imgui.h"
#include "misc/cpp/imgui_stdlib.h"

namespace battery::ui {
void ExperimentEditor::Impl::draw_shell_randomness() {
    if (ImGui::Checkbox("Stochastic rupture / pressure-dependent waiting time", &stochastic_shell))
        form::changed("stochastic_shell");
    if (!stochastic_shell) return;
    form::input("Maximum weakening next to an open tile [0..1)", &shell_neighbor_weakening);
    form::input("Area opened per event [% of original tile]", &shell_fragment_percent);
    form::caption("Random seed (same seed repeats the experiment)");
    ImGui::SetNextItemWidth(-1);
    if (ImGui::InputScalar("##shell-seed", ImGuiDataType_U64, &shell_seed)) form::changed("shell_seed");
    if (ImGui::Button("New rupture realization")) { ++shell_seed; form::changed("shell_seed"); }
    form::hint("Probability grows with time and excess pressure. Open neighbours lower the local "
               "pressure barrier. These effective parameters are not yet calibrated.");
}
void ExperimentEditor::Impl::draw_shell() {
    using J = nlohmann::json;
    const auto& a = document.draft.at("assembly");
    if (form::begin_combo("Battery", selected.c_str())) {
        for (const auto& b : a.at("batteries")) {
            const auto id = b.at("id").get<std::string>();
            if (ImGui::Selectable(id.c_str(), selected == id))
                selected = id;
        }
        ImGui::EndCombo();
    }
    form::combo("Face", &shell_face, "-X\0+X\0-Y\0+Y\0-Z bottom\0+Z top\0");
    const char* faces[] = {"-x", "+x", "-y", "+y", "-z", "+z"};
    const std::string f = faces[shell_face];
    const J* model = nullptr;
    for (const auto& b : a.at("batteries"))
        if (b.at("id") == selected)
            for (const auto& m : document.draft.at("battery_models"))
                if (m.at("id") == b.at("model_id") && m.at("revision") == b.at("model_revision"))
                    model = &m;
    if (!model || model->at("shell").is_null()) {
        ImGui::TextWrapped("Select a battery with a physical casing.");
        return;
    }
    const std::uint64_t rev = document.revision();
    const bool needs_reload = shell_owner != selected || shell_cache_face != shell_face ||
                              shell_cache_revision != rev || shell_source.is_null();
    if (needs_reload) {
        J explicit_channels = J::array();
        for (const auto& ch : a.at("gas_network").at("channels"))
            if (ch.value("port_id", "") == selected + ":case:" + f + ":outer" && ch.contains("damage_opening"))
                explicit_channels.push_back(ch);
        const J source = {*model, f, a.at("vent_connections"), explicit_channels};
        if (shell_owner != selected || source != shell_source) {
            if (shell_dirty) {
                commit_panel_edits();
                if (shell_dirty)
                    ImGui::TextWrapped("Correct or discard the pending shell input before changing face.");
                return;
            }
            shell_owner = selected;
            shell_source = source;
            const auto& sh = model->at("shell");
            face_material = {{"material_id", sh.at("material_id")},
                             {"thickness_m", sh.at("thickness_m")},
                             {"density_kg_m3", sh.at("density_kg_m3")},
                             {"specific_heat_j_kg_k", sh.at("specific_heat_j_kg_k")},
                             {"conductivity_w_per_m_k", sh.at("conductivity_w_per_m_k")},
                             {"damage_onset_k", sh.value("damage_onset_k", 500.)},
                             {"damage_rate_per_s", sh.value("damage_rate_per_s", 0.)},
                             {"damage_scale_k", sh.value("damage_scale_k", 25.)},
                             {"destroyed_conductance_factor", sh.value("destroyed_conductance_factor", .01)}};
            if (sh.contains("face_materials") && sh.at("face_materials").contains(f))
                face_material.update(sh.at("face_materials").at(f));
            face_channel = {{"kind", "rupture"},
                            {"opening_pressure_pa", 80000},
                            {"strength_reference_k", 300},
                            {"strength_temperature_scale_k", 300},
                            {"discharge_coefficient", .7}};
            gas_destination.clear();
            opening_kind = 0;
            for (const auto& v : model->at("vents"))
                if (v.at("port_suffix") == "case:" + f + ":outer") {
                    face_channel = v.at("channel");
                    opening_kind = 1;
                    for (const auto& r : a.at("vent_connections"))
                        if (r.at("battery_id") == selected && r.at("vent_id") == v.at("id"))
                            gas_destination = r.at("to");
                }
            shell_explicit_routes = !explicit_channels.empty();
            if (shell_explicit_routes) { face_channel = explicit_channels.front(); opening_kind = 1; }
            const auto o = face_channel.value("damage_opening", J::object());
            stochastic_shell = o.value("mode", "stochastic_plate") == "stochastic_plate";
            shell_neighbor_weakening = o.value("neighbor_weakening", .5);
            shell_fragment_percent = 100. * o.value("front_fragment_fraction", .005);
            shell_seed = o.value("seed", std::uint64_t{1});
            opening_pressure_kpa = face_channel.value("opening_pressure_pa", 80000.) / 1000;
            area_rate = o.value("area_rate_per_s", 1.);
            fracture_energy = o.value("fracture_energy_j_per_m2", 200.);
            weak_factor = .4;
            weak_size_mm = 1;
            valve_center_mm[0] = valve_center_mm[1] = 0;
            if (o.contains("valve")) {
                opening_kind = 2;
                const auto& v = o.at("valve");
                weak_factor = v.at("pressure_factor");
                weak_size_mm = v.at("radius_m").get<double>() * 1000;
                for (int k = 0; k < 2; ++k)
                    valve_center_mm[k] = v.at("center_m")[k].get<double>() * 1000;
            } else if (o.value("seam_width_m", 0.) > 0) {
                opening_kind = 3;
                weak_factor = o.value("seam_strength_factor", .4);
                weak_size_mm = o.at("seam_width_m").get<double>() * 1000;
            }
            if (gas_destination.empty())
                for (const auto& g : a.at("gas_network").at("compartments"))
                    if (!g.contains("contents_id")) {
                        gas_destination = g.at("id");
                        break;
                    }
        }
        shell_cache_revision = rev;
        shell_cache_face = shell_face;
        shell_cache_owner = selected;
    }
    form::FieldChanges fields([&](std::string_view) { shell_dirty = true; });
    if (shell_explicit_routes) {
        ImGui::TextWrapped("Imported face: local gas routes. Editing randomness preserves each "
                           "route, pressure threshold and weak valve/seam.");
        draw_shell_randomness();
        ImGui::TextWrapped("Valid changes apply when you leave the field. Run a new snapshot to use them.");
        return;
    }
    ImGui::TextWrapped(
        "Only the selected battery and face. Other instances keep their model. No timed ignition.");
    auto number = [&](const char* label, const char* key, double scale = 1., double offset = 0.) {
        form::number(face_material, key, label, scale, offset);
    };
    auto material = face_material.at("material_id").get<std::string>();
    if (form::text_input("Material ID", &material))
        face_material["material_id"] = material;
    ImGui::TextWrapped("Physical plate: own temperature, heat capacity and irreversible damage. "
                       "Contact subdivisions are not separate shell materials.");
    number("Plate thickness mm", "thickness_m", 1000.);
    number("Plate density kg/m3", "density_kg_m3");
    number("Plate specific heat J/(kg K)", "specific_heat_j_kg_k");
    for (int k = 0; k < 3; ++k) {
        const char* labels[] = {"Thermal conductivity X [W/(m K)]", "Thermal conductivity Y [W/(m K)]",
                                "Thermal conductivity Z [W/(m K)]"};
        double x = face_material["conductivity_w_per_m_k"][k];
        if (form::input(labels[k], &x, "%.8g", "conductivity_w_per_m_k"))
            face_material["conductivity_w_per_m_k"][k] = x;
    }
    number("Damage onset C", "damage_onset_k", 1., -273.15);
    number("Damage rate 1/s", "damage_rate_per_s");
    number("Damage temperature scale K", "damage_scale_k");
    number("Destroyed conductivity factor", "destroyed_conductance_factor");
    ImGui::SeparatorText("Pressure opening / gas path");
    if (form::combo("Opening", &opening_kind,
                "Sealed (no gas path)\0Panel rupture\0Weak circular valve\0Weak perimeter seam\0"))
        shell_dirty = true;
    if (opening_kind) {
        form::input("Rupture pressure difference [kPa]", &opening_pressure_kpa, "%.8g",
                    "opening_pressure_pa");
        form::input("Opening rate [1/s]", &area_rate, "%.8g", "area_rate_per_s");
        draw_shell_randomness();
        form::input("Energy needed to rupture unit area [J/m2]", &fracture_energy, "%.8g",
                    "fracture_energy_j_per_m2");
        if (opening_kind >= 2) {
            form::input("Valve / seam strength relative to plate [0..1]", &weak_factor, "%.8g",
                        "pressure_factor");
            form::input(opening_kind == 2 ? "Valve radius [mm]" : "Perimeter seam width [mm]", &weak_size_mm,
                        "%.8g", opening_kind == 2 ? "radius_m" : "seam_width_m");
            if (opening_kind == 2) {
                form::input("Valve center U [mm]", &valve_center_mm[0], "%.8g", "valve_center");
                form::input("Valve center V [mm]", &valve_center_mm[1], "%.8g", "valve_center");
            }
        }
        if (form::begin_combo("Gas destination", gas_destination.c_str())) {
            if (ImGui::Selectable("outside_domain", gas_destination == "outside_domain")) {
                shell_dirty = true;
                gas_destination = "outside_domain";
            }
            for (const auto& g : a.at("gas_network").at("compartments")) {
                if (g.value("contents_id", "") == selected)
                    continue;
                auto id = g.at("id").get<std::string>();
                if (ImGui::Selectable(id.c_str(), id == gas_destination)) {
                    shell_dirty = true;
                    gas_destination = id;
                }
            }
            ImGui::EndCombo();
        }
        ImGui::TextWrapped("The face shares a rupture model across its thermal tiles. Stochastic rupture "
                           "favours highly loaded areas and the neighbours of existing openings. "
                           "Deterministic mode follows the highest-load connected front. "
                           "Valve/seam lowers local strength; thermal tiles keep their own temperature. "
                           "Unloading can arrest the front. Thermal damage does not heal.");
    }
    ImGui::TextWrapped("Valid face changes apply automatically when you leave the field.");
}
} // namespace battery::ui
