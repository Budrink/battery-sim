#include "editor/editor_internal.hpp"
#include "shared/form_fields.hpp"
#include "battery_native/contracts/experiment_editing.hpp"
#include "battery_native/contracts/enclosure_medium.hpp"
#include "battery_native/contracts/enclosure_openings.hpp"
#include "imgui.h"
#include "misc/cpp/imgui_stdlib.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace battery::ui {
const nlohmann::json& ExperimentEditor::Impl::cached_enclosures() {
    const auto rev = document.revision();
    if (!enclosure_cache_revision || *enclosure_cache_revision != rev) {
        enclosure_cache = editable_enclosures(document.draft);
        enclosure_cache_revision = rev;
    }
    return enclosure_cache;
}
void ExperimentEditor::Impl::fit_enclosure_to_assembly(nlohmann::json& properties, double margin_m) {
    using J = nlohmann::json;
    std::array<double, 3> lo{1e9, 1e9, 1e9}, hi{-1e9, -1e9, -1e9};
    bool any = false;
    auto expand = [&](const std::array<double, 3>& c, const std::array<double, 3>& h) {
        for (int k = 0; k < 3; ++k) {
            lo[k] = std::min(lo[k], c[k] - h[k]);
            hi[k] = std::max(hi[k], c[k] + h[k]);
        }
        any = true;
    };
    const auto& a = document.draft.at("assembly");
    const auto& models = document.draft.at("battery_models");
    for (const auto& b : a.at("batteries")) {
        const auto& p = b.at("pose").at("position_m");
        const std::array<double, 3> c{p[0].get<double>(), p[1].get<double>(), p[2].get<double>()};
        std::array<double, 3> h{0.015, 0.015, 0.035};
        for (const auto& m : models) {
            if (m.at("id") == b.at("model_id") && m.at("revision") == b.at("model_revision")) {
                const auto& g = m.at("geometry");
                const auto& d = g.at("dimensions_m");
                const double t = (m.contains("shell") && m.at("shell").is_object())
                                     ? m.at("shell").value("thickness_m", 0.)
                                     : 0.;
                if (g.value("kind", "") == "cylinder") {
                    const double r = d[0].get<double>() + t;
                    h = {r, r, 0.5 * d[1].get<double>() + t};
                } else {
                    h = {0.5 * d[0].get<double>() + t, 0.5 * d[1].get<double>() + t, 0.5 * d[2].get<double>() + t};
                }
                break;
            }
        }
        expand(c, h);
    }
    if (a.contains("passive_cells")) {
        const auto styles = document.draft.value("metadata", J::object()).value("visual_materials", J::object());
        for (const auto& obj : a.at("passive_cells")) {
            const auto mat = obj.value("material_id", "");
            if (styles.value(mat, "") == "enclosure") continue;
            if (!obj.contains("pose") || !obj.contains("geometry") || !obj.at("geometry").contains("dimensions_m"))
                continue;
            const auto& p = obj.at("pose").at("position_m");
            const auto& d = obj.at("geometry").at("dimensions_m");
            if (d.size() < 3) continue;
            expand({p[0].get<double>(), p[1].get<double>(), p[2].get<double>()},
                   {0.5 * d[0].get<double>(), 0.5 * d[1].get<double>(), 0.5 * d[2].get<double>()});
        }
    }
    if (!any) {
        properties["inside_dimensions_m"] = {0.12, 0.12, 0.08};
        properties["position_m"] = {0.0, 0.0, 0.0};
        return;
    }
    std::array<double, 3> size{}, center{};
    for (int k = 0; k < 3; ++k) {
        size[k] = std::max(0.04, (hi[k] - lo[k]) + 2. * margin_m);
        center[k] = 0.5 * (lo[k] + hi[k]);
    }
    properties["inside_dimensions_m"] = {size[0], size[1], size[2]};
    properties["position_m"] = {center[0], center[1], center[2]};
}
void ExperimentEditor::Impl::create_auto_fit_case() {
    using J = nlohmann::json;
    if (enclosure_id.empty()) enclosure_id = "case";
    std::string gas_id;
    for (const auto& g : document.draft.at("assembly").at("gas_network").at("compartments")) {
        if (g.contains("contents_id") || g.contains("local_equilibrium")) continue;
        gas_id = g.at("id").get<std::string>();
        break;
    }
    if (gas_id.empty())
        throw std::runtime_error("No free cavity gas compartment available for the case");
    J props = {{"inside_dimensions_m", {.12, .12, .08}},
               {"position_m", {0, 0, 0}},
               {"thickness_m", .002},
               {"material_id", "demo-case"},
               {"density_kg_m3", 1200},
               {"specific_heat_j_kg_k", 1200},
               {"conductivity_w_per_m_k", {.2, .2, .2}},
               {"initial_temperature_k", 298.15},
               {"ambient_temperature_k", 298.15},
               {"gas_contact_h_w_m2_k", 10},
               {"ambient_h_w_m2_k", 0},
               {"damage_onset_k", 500},
               {"damage_rate_per_s", 0},
               {"damage_scale_k", 40},
               {"gas_cell_size_m", .02},
               {"solid_contact_h_w_m2_k", 10},
               {"gas_discharge_coefficient", .7}};
    fit_enclosure_to_assembly(props, 0.015);
    enclosure_gas = gas_id;
    const std::string cid = enclosure_id;
    const std::string sel = selected;
    visual.show_enclosure = true;
    start_edit("add case", [cid, gas_id, props, sel](const J& draft) {
        auto updated = set_enclosure(draft, cid, gas_id, props);
        auto preview = build_preview_from_draft(updated);
        return EditResult{std::move(updated), sel,
                          "Case '" + cid + "' created and fitted around assembly. Edit walls/openings in Case / openings.",
                          std::move(preview)};
    });
}
void ExperimentEditor::Impl::draw_enclosure_medium_and_flow() {
    const auto& meshes = cached_enclosures();
    if (!meshes.contains(enclosure_id))
        return;

    const auto flow = analyze_enclosure_flow(document.draft, enclosure_id);
    auto med = flow.medium;
    auto circ = flow.circulation;
    const auto presets = cavity_medium_presets();

    ImGui::SeparatorText("1. Cavity Medium (Gas / Dielectric Fluid)");
    // Segmented kind selector: Gas vs Dielectric Liquid
    const bool is_liq = med.is_liquid();
    const float btn_w = std::max(80.f, (ImGui::GetContentRegionAvail().x - 6.f) * 0.5f);
    auto kind_btn = [&](const char* label, bool active, const std::string& target_preset) {
        if (active) {
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4{0.12f, 0.44f, 0.48f, 1.f});
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4{0.16f, 0.52f, 0.56f, 1.f});
        }
        if (ImGui::Button(label, {btn_w, 0.f}) && !active) {
            try {
                auto next_med = cavity_medium_preset(target_preset);
                next_med.initial_temperature_k = med.initial_temperature_k;
                auto updated = set_enclosure_medium(document.draft, enclosure_id, cavity_medium_to_json(next_med));
                if (next_med.is_liquid()) {
                    const auto next_flow = analyze_enclosure_flow(updated, enclosure_id);
                    if (!next_flow.has_inlet || !next_flow.has_outlet) {
                        const char* axis_codes[] = {"x", "y", "z"};
                        updated = add_enclosure_flow_pair(updated, enclosure_id, axis_codes[flow_pair_axis], 0., true);
                    }
                }
                document.replace(std::move(updated), "cavity medium");
                flow_panel_error.clear();
                message = next_med.is_liquid()
                              ? "Cavity medium switched to " + next_med.name + " with active IN/OUT flow ports."
                              : "Cavity medium switched to " + next_med.name + ".";
            } catch (const std::exception& e) {
                flow_panel_error = e.what();
            }
        }
        if (active)
            ImGui::PopStyleColor(2);
    };
    kind_btn("Gas (Air / N2)", !is_liq, "air");
    ImGui::SameLine();
    kind_btn("Dielectric Liquid", is_liq, "synthetic_pao");

    // Preset combo filtered by active kind
    ImGui::SetNextItemWidth(-1);
    if (ImGui::BeginCombo("##medium_preset", med.name.c_str())) {
        for (const auto& p : presets) {
            if (p.is_liquid() != is_liq)
                continue;
            if (ImGui::Selectable(p.name.c_str(), p.preset == med.preset)) {
                try {
                    auto next_med = p;
                    next_med.initial_temperature_k = med.initial_temperature_k;
                    document.replace(
                        set_enclosure_medium(document.draft, enclosure_id, cavity_medium_to_json(next_med)),
                        "cavity medium preset");
                    flow_panel_error.clear();
                } catch (const std::exception& e) {
                    flow_panel_error = e.what();
                }
            }
        }
        ImGui::EndCombo();
    }

    float init_t_c = float(med.initial_temperature_k - 273.15);
    ImGui::SetNextItemWidth(-120.f);
    if (ImGui::DragFloat("Initial T [C]##med_t", &init_t_c, 0.5f, -30.f, 120.f, "%.1f") &&
        ImGui::IsItemDeactivatedAfterEdit()) {
        try {
            med.initial_temperature_k = double(init_t_c) + 273.15;
            document.replace(set_enclosure_medium(document.draft, enclosure_id, cavity_medium_to_json(med)),
                             "medium temperature");
            flow_panel_error.clear();
        } catch (const std::exception& e) {
            flow_panel_error = e.what();
        }
    }
    if (!is_liq) {
        float o2_pct = float(med.oxidizer_mass_fraction * 100.0);
        ImGui::SetNextItemWidth(-120.f);
        if (ImGui::DragFloat("Initial O2 [%]##med_o2", &o2_pct, 0.2f, 0.f, 100.f, "%.1f") &&
            ImGui::IsItemDeactivatedAfterEdit()) {
            try {
                med.oxidizer_mass_fraction = std::clamp(double(o2_pct) * 0.01, 0., 1.);
                med.preset = "custom_gas";
                document.replace(set_enclosure_medium(document.draft, enclosure_id, cavity_medium_to_json(med)),
                                 "gas oxygen");
                flow_panel_error.clear();
            } catch (const std::exception& e) {
                flow_panel_error = e.what();
            }
        }
    } else {
        ImGui::TextDisabled("rho=%.0f kg/m3  cp=%.0f J/kgK  T_boil=%.0f C  O2=0%%", med.density_kg_m3,
                            med.specific_heat_j_kg_k, med.boiling_point_c);
    }

    // Section 2: Openings & Ports
    draw_case_openings();

    // Section 3: Circulation & Pump / Fan
    ImGui::SeparatorText(is_liq ? "3. Immersion Pump & Cooling Loop" : "3. Forced Ventilation & Blower");
    const bool forced = circ.is_forced();
    auto mode_btn = [&](const char* label, bool active, const char* target_mode) {
        if (active) {
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4{0.12f, 0.44f, 0.48f, 1.f});
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4{0.16f, 0.52f, 0.56f, 1.f});
        }
        if (ImGui::Button(label, {btn_w, 0.f}) && !active) {
            try {
                circ.mode = target_mode;
                if (circ.is_forced() && (!flow.has_inlet || !flow.has_outlet)) {
                    const char* axis_codes[] = {"x", "y", "z"};
                    document.replace(
                        add_enclosure_flow_pair(document.draft, enclosure_id, axis_codes[flow_pair_axis], 0., true),
                        "enable forced circulation");
                    message = "Added Inlet + Outlet port pair and enabled active circulation.";
                } else {
                    if (circ.is_forced() && circ.flow_rate_l_min <= 0. && circ.delta_p_pa <= 0. &&
                        circ.pump_power_w <= 0.) {
                        circ.drive_mode = "flow_rate";
                        circ.flow_rate_l_min = is_liq ? 12.0 : 180.0;
                    }
                    document.replace(
                        set_enclosure_circulation(document.draft, enclosure_id, circulation_to_json(circ)),
                        "circulation mode");
                }
                flow_panel_error.clear();
            } catch (const std::exception& e) {
                flow_panel_error = e.what();
            }
        }
        if (active)
            ImGui::PopStyleColor(2);
    };
    mode_btn(is_liq ? "Passive Bath" : "Passive Vent", !forced, "passive");
    ImGui::SameLine();
    mode_btn(is_liq ? "Active Pump" : "Forced Fan", forced, "forced");

    // Status banner + 1-click IN/OUT port pair helper whenever ports are missing
    const bool missing_ports = forced && (!flow.has_inlet || !flow.has_outlet);
    if (missing_ports || flow.status_code == "warning_liquid_vent") {
        ImGui::PushStyleColor(ImGuiCol_Text,
                              missing_ports ? ImVec4{1.0f, 0.48f, 0.36f, 1.f} : ImVec4{1.0f, 0.78f, 0.32f, 1.f});
        ImGui::TextWrapped("%s", flow.message.c_str());
        ImGui::PopStyleColor();
    } else {
        ImGui::TextColored({0.46f, 0.88f, 0.82f, 1.f}, "%s", flow.message.c_str());
    }

    if (forced || !flow.has_inlet || !flow.has_outlet) {
        int active_axis = -1;
        if (flow.has_inlet && flow.has_outlet && flow.has_flow_direction) {
            const double ax = std::abs(flow.flow_dir[0]), ay = std::abs(flow.flow_dir[1]),
                         az = std::abs(flow.flow_dir[2]);
            active_axis = (az >= ax && az >= ay) ? 2 : (ay > ax ? 1 : 0);
        }
        ImGui::TextDisabled("Flow orientation (IN -> OUT):");
        const char* labels[] = {"Cross X", "Cross Y", "Axial Z"};
        const char* axis_codes[] = {"x", "y", "z"};
        const float obtn_w = std::max(54.f, (ImGui::GetContentRegionAvail().x - 12.f) / 3.f);
        for (int a = 0; a < 3; ++a) {
            if (a > 0) ImGui::SameLine();
            const bool active = (active_axis == a);
            if (active) {
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4{0.12f, 0.44f, 0.48f, 1.f});
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4{0.16f, 0.52f, 0.56f, 1.f});
            }
            if (ImGui::Button(labels[a], {obtn_w, 0.f})) {
                try {
                    flow_pair_axis = a;
                    document.replace(add_enclosure_flow_pair(document.draft, enclosure_id, axis_codes[a], 0., true),
                                     "set flow orientation");
                    flow_panel_error.clear();
                    message = std::string("Flow orientation set to ") + labels[a] + ".";
                } catch (const std::exception& e) {
                    flow_panel_error = e.what();
                }
            }
            if (active) ImGui::PopStyleColor(2);
        }
    }

    auto commit_circ = [&](const char* label) {
        try {
            document.replace(set_enclosure_circulation(document.draft, enclosure_id, circulation_to_json(circ)),
                             label);
            flow_panel_error.clear();
        } catch (const std::exception& e) {
            flow_panel_error = e.what();
        }
    };

    if (forced) {
        const char* drive_keys[] = {"flow_rate", "delta_p", "pump_power"};
        const char* drive_names[] = {"Flow rate [L/min]", "Head / Pressure dP [Pa]", "Drive Power [W]"};
        int drive_idx = 0;
        for (int i = 0; i < 3; ++i)
            if (circ.drive_mode == drive_keys[i])
                drive_idx = i;
        ImGui::SetNextItemWidth(-1);
        if (ImGui::Combo("##drive_mode", &drive_idx, drive_names, 3)) {
            circ.drive_mode = drive_keys[drive_idx];
            if (flow.forced_active) {
                circ.flow_rate_l_min = flow.effective_flow_l_min;
                circ.delta_p_pa = flow.effective_delta_p_pa;
                circ.pump_power_w = flow.effective_pump_power_w;
            }
            commit_circ("circulation drive mode");
        }

        ImGui::SetNextItemWidth(-120.f);
        if (circ.drive_mode == "flow_rate") {
            float q = float(circ.flow_rate_l_min);
            if (ImGui::DragFloat("Flow [L/min]", &q, is_liq ? 0.5f : 5.f, 0.f, is_liq ? 200.f : 5000.f, "%.1f") &&
                ImGui::IsItemDeactivatedAfterEdit()) {
                circ.flow_rate_l_min = std::max(0., double(q));
                commit_circ("flow rate");
            }
        } else if (circ.drive_mode == "delta_p") {
            float dp = float(circ.delta_p_pa);
            if (ImGui::DragFloat("Head dP [Pa]", &dp, 10.f, 0.f, 50000.f, "%.1f") &&
                ImGui::IsItemDeactivatedAfterEdit()) {
                circ.delta_p_pa = std::max(0., double(dp));
                commit_circ("pump head");
            }
        } else {
            float pw = float(circ.pump_power_w);
            if (ImGui::DragFloat("Power [W]", &pw, 0.5f, 0.f, 5000.f, "%.2f") &&
                ImGui::IsItemDeactivatedAfterEdit()) {
                circ.pump_power_w = std::max(0., double(pw));
                commit_circ("pump power");
            }
            float eff = float(circ.pump_efficiency * 100.0);
            ImGui::SetNextItemWidth(-120.f);
            if (ImGui::DragFloat("Efficiency [%]", &eff, 1.f, 10.f, 95.f, "%.0f") &&
                ImGui::IsItemDeactivatedAfterEdit()) {
                circ.pump_efficiency = std::clamp(double(eff) * 0.01, 0.05, 0.98);
                commit_circ("pump efficiency");
            }
        }

        if (flow.forced_active) {
            ImGui::TextDisabled("Q=%.1f L/min | dP=%.0f Pa | P=%.2f W | v_in=%.2f m/s (%s)",
                                flow.effective_flow_l_min, flow.effective_delta_p_pa,
                                flow.effective_pump_power_w, flow.inlet_velocity_m_s,
                                flow.flow_axis_label.c_str());
        }

        const char* loop_keys[] = {"open_ambient", "closed_radiator", "active_chiller"};
        const char* loop_names[] = {"Open Loop (Ambient Intake)", "Closed Loop + Radiator",
                                    "Closed Loop + Active Chiller"};
        int loop_idx = 0;
        for (int i = 0; i < 3; ++i)
            if (circ.loop_type == loop_keys[i])
                loop_idx = i;
        ImGui::SetNextItemWidth(-1);
        if (ImGui::Combo("##loop_type", &loop_idx, loop_names, 3)) {
            circ.loop_type = loop_keys[loop_idx];
            commit_circ("cooling loop type");
        }
        float amb_c = float(circ.ambient_temperature_k - 273.15);
        ImGui::SetNextItemWidth(-120.f);
        if (ImGui::DragFloat("Ambient [C]##circ_amb", &amb_c, 0.5f, -30.f, 70.f, "%.1f") &&
            ImGui::IsItemDeactivatedAfterEdit()) {
            circ.ambient_temperature_k = double(amb_c) + 273.15;
            commit_circ("circulation ambient");
        }
        if (circ.loop_type == "closed_radiator" || circ.loop_type == "active_chiller") {
            float rad = float(circ.radiator_g_w_k);
            ImGui::SetNextItemWidth(-120.f);
            if (ImGui::DragFloat("Radiator UA [W/K]", &rad, 5.f, 0.f, 2000.f, "%.0f") &&
                ImGui::IsItemDeactivatedAfterEdit()) {
                circ.radiator_g_w_k = std::max(0., double(rad));
                commit_circ("radiator conductance");
            }
        }
        if (circ.loop_type == "active_chiller") {
            float in_c = float(circ.inlet_temperature_k - 273.15);
            ImGui::SetNextItemWidth(-120.f);
            if (ImGui::DragFloat("Chiller T_in [C]", &in_c, 0.5f, -10.f, 55.f, "%.1f") &&
                ImGui::IsItemDeactivatedAfterEdit()) {
                circ.inlet_temperature_k = double(in_c) + 273.15;
                commit_circ("chiller setpoint");
            }
        }
    }

    if (!flow_panel_error.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4{1.0f, 0.40f, 0.35f, 1.f});
        ImGui::TextWrapped("%s", flow_panel_error.c_str());
        ImGui::PopStyleColor();
    }
    ImGui::SeparatorText("4. Case Walls & Thermal Mesh");
}
void ExperimentEditor::Impl::draw_enclosure() {
    using J = nlohmann::json;
    form::FieldChanges selection({});
    const auto& cases = cached_enclosures();
    if (!cases.empty()) {
        ImGui::SetNextItemWidth(-1);
        if (form::begin_combo("##case-selection", enclosure_id.c_str())) {
            for (const auto& [id, spec] : cases.items())
                if (ImGui::Selectable(id.c_str(), id == enclosure_id))
                    enclosure_id = id;
            ImGui::EndCombo();
        }
    }
    // The selected object's identifier is not a creation draft. Editing it
    // used to switch the whole panel to Add case and hide the hole tool.
    ImGui::BeginDisabled(!cases.empty());
    form::text_input("Case ID", &enclosure_id);
    ImGui::EndDisabled();
    draw_enclosure_medium_and_flow();
    static const J empty = J::object();
    const auto& registry = document.draft.contains("metadata") &&
                                   document.draft.at("metadata").contains("editor_enclosures")
        ? document.draft.at("metadata").at("editor_enclosures") : empty;
    const bool explicit_case =
        registry.contains(enclosure_id) && registry.at(enclosure_id).contains("explicit_mesh");
    const auto property_source =
        registry.contains(enclosure_id) ? registry.at(enclosure_id).at("properties") : J();
    if (enclosure_loaded != enclosure_id || enclosure_properties.is_null() ||
        enclosure_source != property_source) {
        if (enclosure_dirty) {
            commit_panel_edits();
            if (enclosure_dirty)
                ImGui::TextWrapped("Correct or discard the pending case input before changing case.");
            return;
        }
        enclosure_source = property_source;
        enclosure_loaded = enclosure_id;
        enclosure_properties = {{"inside_dimensions_m", {.12, .12, .08}},
                                {"position_m", {0, 0, 0}},
                                {"thickness_m", .002},
                                {"material_id", "demo-case"},
                                {"density_kg_m3", 1200},
                                {"specific_heat_j_kg_k", 1200},
                                {"conductivity_w_per_m_k", {.2, .2, .2}},
                                {"initial_temperature_k", 298.15},
                                {"ambient_temperature_k", 298.15},
                                {"gas_contact_h_w_m2_k", 10},
                                {"ambient_h_w_m2_k", 0},
                                {"damage_onset_k", 500},
                                {"damage_rate_per_s", 0},
                                {"damage_scale_k", 40},
                                {"gas_cell_size_m", .02},
                                {"solid_contact_h_w_m2_k", 10},
                                {"gas_discharge_coefficient", .7}};
        if (registry.contains(enclosure_id)) {
            enclosure_properties = registry.at(enclosure_id).at("properties");
            enclosure_gas = registry.at(enclosure_id).value("gas_compartment", "");
        }
        const J defaults = {
            {"gas_cell_size_m", .02}, {"solid_contact_h_w_m2_k", 10}, {"gas_discharge_coefficient", .7}};
        for (const auto& [key, value] : defaults.items())
            if (!enclosure_properties.contains(key))
                enclosure_properties[key] = value;
        if (!explicit_case)
            enclosure_properties["volumetric_heat_capacity_j_m3_k"] =
                enclosure_properties.at("density_kg_m3").get<double>() *
                enclosure_properties.at("specific_heat_j_kg_k").get<double>();
    }
    auto& p = enclosure_properties;
    const bool existing = registry.contains(enclosure_id);
    if (!existing) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4{.10f, .42f, .34f, 1.f});
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4{.14f, .54f, .44f, 1.f});
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4{.12f, .64f, .50f, 1.f});
        if (ImGui::Button("+ Create case (auto-fit to batteries)")) {
            fit_enclosure_to_assembly(p, 0.015);
            if (enclosure_gas.empty())
                for (const auto& g : document.draft.at("assembly").at("gas_network").at("compartments"))
                    if (!g.contains("contents_id") && !g.contains("local_equilibrium")) {
                        enclosure_gas = g.at("id").get<std::string>();
                        break;
                    }
            visual.show_enclosure = true;
            enclosure_dirty = true;
        }
        ImGui::PopStyleColor(3);
        ImGui::SameLine();
        if (ImGui::Button("Create with values below")) {
            visual.show_enclosure = true;
            enclosure_dirty = true;
        }
        ImGui::Spacing();
    } else if (!explicit_case) {
        if (ImGui::Button("Auto-fit case to batteries (+15 mm)")) {
            fit_enclosure_to_assembly(p, 0.015);
            enclosure_dirty = true;
        }
        ImGui::Spacing();
    }
    form::FieldChanges case_fields([&](std::string_view) { if (existing) enclosure_dirty = true; });
    const J fields_before = {p, enclosure_gas};
    auto number = [&](const char* label, const char* key, double scale = 1., double offset = 0.) {
        form::number(p, key, label, scale, offset);
    };
    auto vector = [&](const char* label, const char* key, double scale) {
        form::vector(p, key, label, scale);
    };
    ImGui::TextWrapped("Six finite-capacity walls. Gas contact and heat loss use the common connectivity "
                       "law. Dimensions are INTERNAL.");
    ImGui::BeginChild("case capabilities", {0, ImGui::GetTextLineHeightWithSpacing() * 3}, false);
    ImGui::TextWrapped(
        "%s", explicit_case
                  ? "Existing gas mesh: dimensions are locked. Openings and wall material remain editable."
                  : "Generated gas mesh: dimensions, openings and wall material are editable.");
    ImGui::EndChild();
    ImGui::BeginDisabled(explicit_case);
    vector("Inside mm", "inside_dimensions_m", 1000);
    vector("Center mm", "position_m", 1000);
    number("Wall thickness mm", "thickness_m", 1000);
    ImGui::EndDisabled();
    auto material = p.at("material_id").get<std::string>();
    if (form::text_input("Wall material ID", &material))
        p["material_id"] = material;
    number("Volumetric heat capacity J/(m3 K)", "volumetric_heat_capacity_j_m3_k");
    if (!explicit_case &&
        p.at("volumetric_heat_capacity_j_m3_k") != fields_before.at(0).at("volumetric_heat_capacity_j_m3_k"))
        p["specific_heat_j_kg_k"] =
            p.at("volumetric_heat_capacity_j_m3_k").get<double>() / p.at("density_kg_m3").get<double>();
    vector("Conductivity W/(m K)", "conductivity_w_per_m_k", 1);
    number("Initial C", "initial_temperature_k", 1, -273.15);
    ImGui::BeginDisabled(explicit_case);
    auto network_number = [&](const char* label, const char* key, double scale = 1., double offset = 0.) {
        if (explicit_case) {
            ImGui::TextWrapped("%s", label);
            ImGui::SetNextItemWidth(-1);
            ImGui::PushID(key);
            ImGui::Button("Defined by existing gas network", {-1, 0});
            ImGui::PopID();
        } else
            number(label, key, scale, offset);
    };
    network_number("Ambient C", "ambient_temperature_k", 1, -273.15);
    network_number("Gas-to-case heat transfer [W/(m2 K)]", "gas_contact_h_w_m2_k");
    network_number("Gas-to-solid heat transfer [W/(m2 K)]", "solid_contact_h_w_m2_k");
    network_number("Gas maximum cell size mm", "gas_cell_size_m", 1000);
    network_number("Gas passage discharge coefficient", "gas_discharge_coefficient");
    network_number("External case cooling [W/(m2 K)]", "ambient_h_w_m2_k");
    form::hint("0 = no external cooling; walls still store and exchange heat.");
    network_number("Damage onset C", "damage_onset_k", 1, -273.15);
    network_number("Damage rate 1/s (0 = rigid)", "damage_rate_per_s");
    network_number("Damage scale K", "damage_scale_k");
    ImGui::TextWrapped("Enclosed gas volume");
    ImGui::SetNextItemWidth(-1);
    if (ImGui::BeginCombo("##enclosed_gas",
                          explicit_case ? "Existing spatial gas network" : enclosure_gas.c_str())) {
        for (const auto& g : document.draft.at("assembly").at("gas_network").at("compartments")) {
            if (g.contains("contents_id") || g.contains("local_equilibrium"))
                continue;
            auto id = g.at("id").get<std::string>();
            if (ImGui::Selectable(id.c_str(), enclosure_gas == id)) {
                enclosure_dirty |= existing;
                enclosure_gas = id;
            }
        }
        ImGui::EndCombo();
    }
    ImGui::SeparatorText("Initial gas in the case");
    if (explicit_case) {
        network_number("Initial gas temperature [C]", "initial_temperature_k");
        network_number("Initial oxygen mass fraction [%]", "initial_oxidizer_mass_fraction");
        network_number("Initial gas mass [mg]", "initial_mass_kg");
        ImGui::TextWrapped(
            "Initial gas state belongs to the existing volumes. R3 chemistry is shared in Gas model / R3.");
    }
    for (auto& g : document.draft.at("assembly").at("gas_network").at("compartments"))
        if (g.at("id") == enclosure_gas) {
            form::FieldChanges gas_fields([&](std::string_view field) { document.field_changed(field); });
            form::number(g, "initial_temperature_k", "Initial gas temperature [C]", 1., -273.15);
            form::number(g, "initial_oxidizer_mass_fraction", "Initial oxygen mass fraction [%]", 100.);
            form::number(g, "initial_mass_kg", "Initial gas mass [mg]", 1e6);
            ImGui::TextWrapped(
                "Initial oxygen is local to this cavity. R3 chemistry is shared in Gas model / R3.");
        }
    ImGui::TextWrapped(
        "Spatial gas mesh is generated in free space at Preview / Run. Solids block passages; narrow gaps "
        "stay open. Openings connect only adjacent gas cells to outside air. No automatic paths through "
        "damaged case walls or wall-to-wall solid seam contacts are inferred.");
    ImGui::EndDisabled();
    if (registry.contains(enclosure_id) && registry.at(enclosure_id).contains("free_volume_m3"))
        ImGui::Text("Free gas volume: %.1f cm3",
                    registry.at(enclosure_id).at("free_volume_m3").get<double>() * 1e6);
    else
        ImGui::TextUnformatted("Free gas volume: defined by existing spatial volumes");
    if (!existing && ImGui::Button("Create case"))
        enclosure_dirty = true;
    ImGui::TextWrapped(existing ? "Valid wall changes apply automatically when you leave the field."
                                : "Creation adds walls and a gas mesh. Review dimensions before creating.");
}
} // namespace battery::ui
