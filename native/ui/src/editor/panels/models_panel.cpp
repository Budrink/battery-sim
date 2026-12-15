#include "editor/editor_internal.hpp"
#include "editor/forms/model_properties.hpp"
#include "battery_native/contracts/datasheet_builder.hpp"
#include "battery_native/contracts/experiment_editing.hpp"
#include "battery_ui/initial_frame.hpp"
#include "imgui.h"
#include "shared/form_fields.hpp"
#include "shared/viewport_input.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>

namespace battery::ui {
void ExperimentEditor::Impl::draw_models() {
    auto& models = document.draft.at("battery_models");
    if (models.empty()) {
        ImGui::TextWrapped("No battery models in this experiment.");
        return;
    }
    const auto& batteries = document.draft.at("assembly").at("batteries");
    // Follow viewport/assembly selection, but allow browsing the whole library independently.
    if (model_selected_battery != selected) {
        model_selected_battery = selected;
        for (const auto& b : batteries)
            if (b.at("id") == selected)
                for (std::size_t i = 0; i < models.size(); ++i)
                    if (models[i].at("id") == b.at("model_id") &&
                        models[i].at("revision") == b.at("model_revision"))
                        model_index = i;
    }
    if (model_index >= models.size())
        model_index = 0;

    battery_catalog.ensure_loaded(file_path);
    ImGui::SeparatorText("Cell Catalog (Ready-made)");
    if (!battery_catalog.error().empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4{1, .6f, .3f, 1});
        ImGui::TextWrapped("%s", battery_catalog.error().c_str());
        ImGui::PopStyleColor();
    }
    const auto& presets = battery_catalog.entries();
    if (!presets.empty()) {
        if (catalog_preset_index >= presets.size())
            catalog_preset_index = 0;
        ImGui::SetNextItemWidth(-1);
        if (ImGui::BeginCombo("##catalog_preset", presets[catalog_preset_index].label.c_str())) {
            for (std::size_t i = 0; i < presets.size(); ++i) {
                ImGui::PushID(static_cast<int>(i));
                if (ImGui::Selectable(presets[i].label.c_str(), catalog_preset_index == i)) {
                    catalog_preset_index = i;
                    catalog_apply_error.clear();
                }
                ImGui::PopID();
            }
            ImGui::EndCombo();
        }
        ImGui::TextWrapped("%s", presets[catalog_preset_index].summary.c_str());
        if (ImGui::IsItemHovered() && presets[catalog_preset_index].model.contains("provenance")) {
            ImGui::BeginTooltip();
            ImGui::PushTextWrapPos(ImGui::GetFontSize() * 32);
            ImGui::TextUnformatted(
                presets[catalog_preset_index].model["provenance"].value("notes", std::string{}).c_str());
            ImGui::PopTextWrapPos();
            ImGui::EndTooltip();
        }
        const bool selected_is_battery = std::any_of(
            batteries.begin(), batteries.end(), [&](const auto& b) { return b.at("id") == selected; });
        const bool apply_slot = ImGui::Button("Apply to pack");
        ImGui::SameLine();
        ImGui::BeginDisabled(!selected_is_battery);
        const bool apply_one = ImGui::Button("Apply to selected cell");
        ImGui::EndDisabled();
        ImGui::SameLine();
        if (ImGui::SmallButton("Refresh"))
            battery_catalog.refresh(battery_catalog.path());

        if (apply_slot || apply_one) {
            try {
                if (apply_one) {
                    apply_catalog_battery(catalog_preset_index, selected);
                    return;
                }
                const auto& chosen = presets[catalog_preset_index].model;
                const std::string target_bid = apply_one ? selected : std::string{};
                auto updated = apply_battery_model_preset(document.draft, chosen, model_index, target_bid);
                document.replace(std::move(updated), "apply battery preset");
                model_edits.synchronize(document.draft);
                for (std::size_t i = 0; i < document.draft.at("battery_models").size(); ++i)
                    if (document.draft["battery_models"][i].at("id") == chosen.at("id") &&
                        document.draft["battery_models"][i].at("revision") == chosen.at("revision"))
                        model_index = i;
                catalog_apply_error.clear();
                message = "Applied battery preset '" + chosen.at("id").get<std::string>() +
                          (apply_one ? ("' to " + selected + ".") : "' to active model slot.");
                return; // document replaced; redraw cleanly next frame
            } catch (const std::exception& e) {
                catalog_apply_error = e.what();
            }
        }
        if (!catalog_apply_error.empty()) {
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4{1, .45f, .3f, 1});
            ImGui::TextWrapped("Preset rejected: %s", catalog_apply_error.c_str());
            ImGui::PopStyleColor();
        }
    } else if (ImGui::SmallButton("Refresh catalog")) {
        battery_catalog.refresh(BatteryCatalog::resolve_default_folder(file_path));
    }

    if (!presets.empty() &&
        ImGui::CollapsingHeader("Custom Cell Designer (Chemistry + Datasheet)", ImGuiTreeNodeFlags_DefaultOpen)) {
        struct ChemChoice {
            const char* label;
            const char* donor_id;
            double default_v;
        };
        static const ChemChoice kChemChoices[] = {
            {"Selected catalog cell (above)", "", 0.0},
            {"LFP (3.30 V, T2 ~237 C)", "a123-anr26650m1-b", 3.301},
            {"NMC111 (3.65 V, T2 ~207 C)", "nmc111-18650-2200mah", 3.65},
            {"NMC532 (3.65 V, T2 ~197 C)", "nmc532-18650-2600mah", 3.65},
            {"NMC622 (3.65 V, T2 ~188 C)", "nmc622-prismatic-50ah", 3.65},
            {"NMC811 (3.73 V, T2 ~175 C)", "lg-inr18650hg2", 3.729},
            {"NCA (3.65 V, T2 ~182 C)", "panasonic-ncr18650pf", 3.651},
            {"LCO (3.70 V, T2 ~195 C)", "lco-18650-2600mah", 3.70},
            {"LTO (2.27 V, T2 ~222 C)", "lto-scib-23ah-prismatic", 2.265},
            {"Na-ion (3.03 V, T2 ~222 C)", "na-ion-3200mah-26700", 3.033},
        };
        const int n_chem = static_cast<int>(sizeof(kChemChoices) / sizeof(kChemChoices[0]));
        ds_chemistry_index = std::clamp(ds_chemistry_index, 0, n_chem - 1);
        if (ImGui::BeginCombo("Calibrated chemistry", kChemChoices[ds_chemistry_index].label)) {
            for (int ci = 0; ci < n_chem; ++ci) {
                if (ImGui::Selectable(kChemChoices[ci].label, ds_chemistry_index == ci)) {
                    ds_chemistry_index = ci;
                    if (ci > 0 && kChemChoices[ci].default_v > 0.0) {
                        ds_nominal_voltage_v = kChemChoices[ci].default_v;
                        ds_custom_id = std::string(kChemChoices[ci].donor_id) + "-custom";
                    }
                    ds_error.clear();
                }
            }
            ImGui::EndCombo();
        }
        std::size_t donor_idx = catalog_preset_index;
        if (ds_chemistry_index > 0) {
            const std::string want_id = kChemChoices[ds_chemistry_index].donor_id;
            for (std::size_t i = 0; i < presets.size(); ++i) {
                if (presets[i].model.value("id", std::string{}) == want_id) {
                    donor_idx = i;
                    break;
                }
            }
        }
        const auto& donor = presets[donor_idx].model;
        ds_active_chem_name = ds_chemistry_index > 0 ? std::string(kChemChoices[ds_chemistry_index].label)
                                                     : presets[donor_idx].label;
        if (const auto sp = ds_active_chem_name.find(' '); sp != std::string::npos && ds_chemistry_index > 0)
            ds_active_chem_name = ds_active_chem_name.substr(0, sp);
        auto seed_from_model = [&](const nlohmann::json& src) {
            const auto& g = src.at("geometry");
            const auto& d = g.at("dimensions_m");
            const auto& sh = src.at("shell");
            const double w_m = sh.value("thickness_m", 0.00025);
            ds_wall_mm = w_m * 1000.0;
            const std::string smat = sh.value("material_id", std::string{});
            ds_shell_material = smat.find("alumin") != std::string::npos ? 2
                                : smat.find("pouch") != std::string::npos ? 3
                                : smat.find("steel") != std::string::npos ? 1 : 0;
            ds_resistance_kind = 0;
            const std::string gk = g.at("kind").get<std::string>();
            if (gk == "cylinder") {
                ds_geometry_kind = 0;
                ds_diameter_mm = 2.0 * (d.at(0).get<double>() + w_m) * 1000.0;
                ds_height_mm = (d.at(1).get<double>() + 2.0 * w_m) * 1000.0;
            } else {
                ds_geometry_kind = (gk == "pouch") ? 2 : 1;
                ds_thickness_mm = (d.at(0).get<double>() + 2.0 * w_m) * 1000.0;
                ds_width_mm = (d.at(1).get<double>() + 2.0 * w_m) * 1000.0;
                ds_prism_height_mm = (d.at(2).get<double>() + 2.0 * w_m) * 1000.0;
            }
            const auto& el = src.at("contents").at("electrical");
            const auto& cv = src.at("contents").at("conversion");
            const double q_c = el.value("nominal_capacity_coulomb", 9000.0);
            ds_capacity_ah = q_c / 3600.0;
            const double e_j = cv.value("full_charge_energy_j", q_c * 3.3);
            ds_nominal_voltage_v = q_c > 0.0 ? e_j / q_c : 3.3;
            ds_resistance_mohm = el.value("resistance_ohm", 0.04) * 1000.0;
            // Estimate total cell mass from active mass + shell mass for initial seed.
            const double active_g = cv.value("mass_kg", 0.038) * 1000.0;
            const double r_out = 0.5 * ds_diameter_mm * 1e-3, h_out = ds_height_mm * 1e-3;
            const double v_shell =
                ds_geometry_kind == 0
                    ? (3.14159265358979323846 * (r_out * r_out * h_out -
                                                 std::pow(std::max(0.0, r_out - w_m), 2) * std::max(0.0, h_out - 2.0 * w_m)))
                    : ((ds_thickness_mm * ds_width_mm * ds_prism_height_mm) * 1e-9 -
                       std::max(0.0, ds_thickness_mm * 1e-3 - 2.0 * w_m) *
                           std::max(0.0, ds_width_mm * 1e-3 - 2.0 * w_m) *
                           std::max(0.0, ds_prism_height_mm * 1e-3 - 2.0 * w_m));
            ds_mass_g = active_g / 0.65 + sh.value("density_kg_m3", 7850.0) * v_shell * 1000.0;
            ds_vent_pressure_mpa =
                (src.contains("vents") && !src.at("vents").empty())
                    ? src.at("vents").at(0).at("channel").value("opening_pressure_pa", 1500000.0) * 1e-6
                    : 1.5;
            ds_custom_id = src.at("id").get<std::string>() + "-custom";
            ds_error.clear();
            ds_initialized = true;
        };
        if (!ds_initialized)
            seed_from_model(models[model_index]);

        ImGui::TextWrapped("Active donor: %s", presets[donor_idx].label.c_str());
        if (ImGui::SmallButton("Seed fields from donor"))
            seed_from_model(donor);

        char id_buf[129]{};
        std::snprintf(id_buf, sizeof(id_buf), "%s", ds_custom_id.c_str());
        if (ImGui::InputText("Custom model ID", id_buf, sizeof(id_buf)))
            ds_custom_id = id_buf;

        ImGui::Combo("Form factor", &ds_geometry_kind, "Cylinder\0Prismatic\0Pouch\0");
        if (ds_geometry_kind == 0) {
            ImGui::InputDouble("Outer diameter [mm]", &ds_diameter_mm, 0.5, 5.0, "%.2f");
            ImGui::InputDouble("Outer height [mm]", &ds_height_mm, 1.0, 5.0, "%.2f");
        } else {
            ImGui::InputDouble("Outer thickness X [mm]", &ds_thickness_mm, 0.5, 5.0, "%.2f");
            ImGui::InputDouble("Outer width Y [mm]", &ds_width_mm, 1.0, 10.0, "%.2f");
            ImGui::InputDouble("Outer height Z [mm]", &ds_prism_height_mm, 1.0, 10.0, "%.2f");
        }
        ImGui::Combo("Shell material", &ds_shell_material, "Donor preset\0Steel\0Aluminum\0Pouch laminate\0");
        ImGui::InputDouble("Wall thickness [mm]", &ds_wall_mm, 0.05, 0.2, "%.3f");
        ImGui::InputDouble("Nominal capacity [Ah]", &ds_capacity_ah, 0.5, 10.0, "%.3f");
        ImGui::InputDouble("Nominal voltage [V]", &ds_nominal_voltage_v, 0.05, 0.1, "%.3f");
        ImGui::InputDouble("Total cell mass [g]", &ds_mass_g, 1.0, 50.0, "%.1f");
        ImGui::InputDouble("Internal resistance [mOhm]", &ds_resistance_mohm, 0.5, 5.0, "%.2f");
        ImGui::Combo("Resistance type", &ds_resistance_kind, "DCIR (total R0+R1)\0ACIR 1 kHz (ohmic R0)\0");
        ImGui::InputDouble("Vent pressure [MPa]", &ds_vent_pressure_mpa, 0.1, 0.5, "%.2f");

        static const char* kGeomNames[] = {"cylinder", "prismatic", "pouch"};
        static const char* kShellNames[] = {"preset", "steel", "aluminum", "pouch_laminate"};
        static const char* kResNames[] = {"dcir", "acir_1khz"};
        nlohmann::json ds_spec = {
            {"id", ds_custom_id},
            {"label", ds_custom_id},
            {"geometry_kind", kGeomNames[std::clamp(ds_geometry_kind, 0, 2)]},
            {"shell_material", kShellNames[std::clamp(ds_shell_material, 0, 3)]},
            {"wall_thickness_mm", ds_wall_mm},
            {"capacity_ah", ds_capacity_ah},
            {"nominal_voltage_v", ds_nominal_voltage_v},
            {"mass_g", ds_mass_g},
            {"resistance_mohm", ds_resistance_mohm},
            {"resistance_kind", kResNames[std::clamp(ds_resistance_kind, 0, 1)]},
            {"vent_pressure_mpa", ds_vent_pressure_mpa},
        };
        if (ds_geometry_kind == 0) {
            ds_spec["outer_dimensions_mm"] = {ds_diameter_mm, ds_height_mm};
        } else {
            ds_spec["outer_dimensions_mm"] = {ds_thickness_mm, ds_width_mm, ds_prism_height_mm};
        }

        nlohmann::json built_preview;
        std::string preview_err;
        try {
            built_preview = build_battery_from_datasheet_with_summary(donor, ds_spec);
            ds_derived_preview = built_preview.at("derived");
            ds_preview_error.clear();
        } catch (const std::exception& e) {
            preview_err = e.what();
            ds_derived_preview = nullptr;
            ds_preview_error = preview_err;
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4{1, .45f, .3f, 1});
            ImGui::TextWrapped("Invalid datasheet: %s", preview_err.c_str());
            ImGui::PopStyleColor();
        }

        const bool ds_valid = preview_err.empty() && built_preview.contains("model");
        const bool selected_is_battery_ds = std::any_of(
            batteries.begin(), batteries.end(), [&](const auto& b) { return b.at("id") == selected; });
        ImGui::BeginDisabled(!ds_valid);
        const bool apply_ds_slot = ImGui::Button("Apply datasheet to slot");
        ImGui::SameLine();
        ImGui::BeginDisabled(!selected_is_battery_ds);
        const bool apply_ds_one = ImGui::Button("Apply datasheet to cell");
        ImGui::EndDisabled();
        ImGui::EndDisabled();

        if (apply_ds_slot || apply_ds_one) {
            try {
                const auto& custom_model = built_preview.at("model");
                const std::string target_bid = apply_ds_one ? selected : std::string{};
                auto updated = apply_battery_model_preset(document.draft, custom_model, model_index, target_bid);
                document.replace(std::move(updated), "apply datasheet battery");
                model_edits.synchronize(document.draft);
                for (std::size_t i = 0; i < document.draft.at("battery_models").size(); ++i)
                    if (document.draft["battery_models"][i].at("id") == custom_model.at("id") &&
                        document.draft["battery_models"][i].at("revision") == custom_model.at("revision"))
                        model_index = i;
                ds_error.clear();
                message = "Applied datasheet cell '" + custom_model.at("id").get<std::string>() +
                          (apply_ds_one ? ("' to " + selected + ".") : "' to active model slot.");
                return;
            } catch (const std::exception& e) {
                ds_error = e.what();
            }
        }
        if (!ds_error.empty()) {
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4{1, .45f, .3f, 1});
            ImGui::TextWrapped("Apply failed: %s", ds_error.c_str());
            ImGui::PopStyleColor();
        }
    }

    const auto title = [](const nlohmann::json& m) {
        return m.at("id").get<std::string>() + " / revision " + m.at("revision").get<std::string>();
    };
    if (ImGui::CollapsingHeader("Advanced Material & Geometry Parameters")) {
    ImGui::SetNextItemWidth(-1);
    if (ImGui::BeginCombo("##model", title(models[model_index]).c_str())) {
        for (std::size_t i = 0; i < models.size(); ++i) {
            ImGui::PushID(static_cast<int>(i));
            if (ImGui::Selectable(title(models[i]).c_str(), model_index == i))
                model_index = i;
            ImGui::PopID();
        }
        ImGui::EndCombo();
    }
    auto& model = models[model_index];
    int count = 0;
    std::string instances;
    for (const auto& b : batteries)
        if (b.at("model_id") == model.at("id") && b.at("model_revision") == model.at("revision")) {
            ++count;
            if (!instances.empty())
                instances += ", ";
            instances += b.at("id").get<std::string>();
        }
    ImGui::TextWrapped("Shared by %d batteries (hover for IDs). Edits affect the next Run simulation.",
                       count);
    if (ImGui::IsItemHovered()) {
        ImGui::BeginTooltip();
        ImGui::PushTextWrapPos(ImGui::GetFontSize() * 28);
        ImGui::TextUnformatted(title(model).c_str());
        ImGui::Text("Used by: %s", instances.empty() ? "none" : instances.c_str());
        ImGui::PopTextWrapPos();
        ImGui::EndTooltip();
    }
    ImGui::PushID(static_cast<int>(model_index));
    auto& edit = model_edits.edit(model_index, model);
    form::FieldChanges model_fields([&](std::string_view) { model_edits.request_validation(); });
    if (edit.value != edit.source) {
        ImGui::TextWrapped("Unapplied input; the last valid model remains active.");
        if (!edit.error.empty()) {
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4{1, .45f, .3f, 1});
            ImGui::TextWrapped("Cannot apply: %s", edit.error.c_str());
            ImGui::PopStyleColor();
        }
        if (ImGui::Button("Discard model input"))
            edit = {model, model, {}, {}};
    }
    draw_model_properties(edit.value);
    ImGui::SeparatorText("Model shape / contents dimensions");
    auto& shape = edit.value.at("geometry");
    const auto kind_s = shape.at("kind").get<std::string>();
    int kind = kind_s == "cylinder" ? 1 : kind_s == "pouch" ? 2 : 0;
    ImGui::TextWrapped("Shape (all batteries using this model)");
    ImGui::SetNextItemWidth(-1);
    if (ImGui::Combo("##model_shape", &kind, "Rectangular prism\0Cylinder\0Pouch\0")) {
        form::changed("geometry.kind");
        const auto d = shape.at("dimensions_m").get<std::vector<double>>();
        if (kind == 1) {
            shape["kind"] = "cylinder";
            if (d.size() >= 3)
                shape["dimensions_m"] = nlohmann::json{std::sqrt(d[0] * d[1] / std::acos(-1.)), d[2]};
        } else {
            shape["kind"] = kind == 2 ? "pouch" : "prismatic";
            if (d.size() == 2)
                shape["dimensions_m"] =
                    nlohmann::json{std::sqrt(std::acos(-1.)) * d[0], std::sqrt(std::acos(-1.)) * d[0], d[1]};
        }
    }
    auto& dimensions = shape.at("dimensions_m");
    for (std::size_t i = 0; i < dimensions.size(); ++i) {
        const double factor = kind == 1 && i == 0 ? 2000. : 1000.;
        double value = dimensions[i].get<double>() * factor;
        const char* caption =
            kind == 1 ? (i == 0 ? "Cylinder diameter [mm]" : "Cylinder height [mm]")
            : kind == 2
                ? (i == 0 ? "Pouch thickness X [mm]" : i == 1 ? "Pouch width Y [mm]" : "Pouch height Z [mm]")
                : (i == 0   ? "Prism width X [mm]"
                   : i == 1 ? "Prism length Y [mm]"
                            : "Prism height Z [mm]");
        if (form::input(caption, &value))
            dimensions[i] = value / factor;
    }
    ImGui::TextWrapped(
        "Dimensions exclude the shell. Mass and total heat capacity are retained. "
        "Cylinder uses an equal-volume thermal prism; pouch uses the same XYZ mesh as a prism. "
        "Review other contacts and gas routes after resizing.");
    ImGui::PopID();
    }
}

void ExperimentEditor::Impl::draw_cell_designer_preview() {
    if (!cell_renderer_ready)
        cell_renderer_ready = cell_preview_renderer.init();

    static const char* kFormBadges[] = {"CYLINDER", "PRISMATIC", "POUCH"};
    static const char* kShellLabels[] = {"Preset", "Steel", "Aluminum", "Pouch laminate"};
    const int gkind = std::clamp(ds_geometry_kind, 0, 2);
    const int skind = std::clamp(ds_shell_material, 0, 3);

    // Header bar matching Tungar Cloud Cell Designer
    ImGui::TextColored({0.38f, 0.90f, 0.82f, 1.f}, "CELL 3D PREVIEW");
    ImGui::SameLine();
    ImGui::TextDisabled("|  %s  |  %s  |  %s",
                        ds_custom_id.empty() ? "custom-cell" : ds_custom_id.c_str(),
                        kFormBadges[gkind], ds_active_chem_name.c_str());
    ImGui::SameLine(std::max(260.f, ImGui::GetContentRegionAvail().x + ImGui::GetCursorPosX() - 185.f));
    ImGui::Checkbox("Spin", &cell_auto_spin);
    ImGui::SameLine();
    if (ImGui::SmallButton("Reset view")) {
        cell_camera = {-0.65f, 0.34f, 1.55f};
    }

    char dim_lbl[96];
    if (gkind == 0)
        std::snprintf(dim_lbl, sizeof(dim_lbl), "Outer: D %.1f x H %.1f mm  |  Wall %.2f mm (%s)",
                      ds_diameter_mm, ds_height_mm, ds_wall_mm, kShellLabels[skind]);
    else
        std::snprintf(dim_lbl, sizeof(dim_lbl), "Outer: %.1f x %.1f x %.1f mm  |  Wall %.2f mm (%s)",
                      ds_thickness_mm, ds_width_mm, ds_prism_height_mm, ds_wall_mm, kShellLabels[skind]);
    ImGui::TextDisabled("%s", dim_lbl);

    // Rebuild isolated single-cell Scenario whenever dimensions or form factor change
    char key_buf[128];
    std::snprintf(key_buf, sizeof(key_buf), "%d|%.3f|%.3f|%.3f|%.3f|%.3f|%d",
                  gkind, ds_diameter_mm, ds_height_mm, ds_thickness_mm, ds_width_mm, ds_prism_height_mm, skind);
    const std::string cur_key(key_buf);
    if (cur_key != cell_preview_key || cell_preview_scenario.cells.empty()) {
        cell_preview_key = cur_key;
        Scenario sc;
        sc.name = "Cell Designer Preview";
        CellConfig cell;
        cell.id = ds_custom_id.empty() ? "cell" : ds_custom_id;
        cell.is_battery = true;
        cell.position_m = {0., 0., 0.};
        cell.thermal_divisions = {1, 1, 1};
        cell.heat_capacity_j_per_k = 100.0;
        cell.initial_temperature_k = 325.0; // renders in clean teal-cyan band on preview palette
        if (gkind == 0) {
            cell.shape = ShapeKind::Cylinder;
            const double r = std::clamp(0.5 * ds_diameter_mm * 1e-3, 0.002, 0.25);
            const double h = std::clamp(ds_height_mm * 1e-3, 0.005, 0.50);
            cell.dimensions_m = {r, h};
        } else {
            cell.shape = (gkind == 2) ? ShapeKind::Pouch : ShapeKind::Prismatic;
            const double x = std::clamp(ds_thickness_mm * 1e-3, 0.002, 0.30);
            const double y = std::clamp(ds_width_mm * 1e-3, 0.005, 0.60);
            const double z = std::clamp(ds_prism_height_mm * 1e-3, 0.005, 0.60);
            cell.dimensions_m = {x, y, z};
        }
        sc.cells.push_back(cell);
        cell_preview_scenario = std::move(sc);
        cell_preview_mesh = build_thermal_mesh(cell_preview_scenario);
        cell_preview_frame = initial_preview_frame(cell_preview_scenario, cell_preview_mesh);
        cell_preview_geometry = VisualGeometry{};
        cell_preview_geometry.solid_materials.assign(1, VisualMaterialKind::Unspecified);
        cell_preview_tex = 0;
    }

    // Reserve space at bottom for the 2x2 derived parameter cards (~168 px)
    const auto avail = ImGui::GetContentRegionAvail();
    const float cards_h = 166.f;
    const float vp_h = std::max(180.f, avail.y - cards_h - 10.f);
    const int w = std::max(64, int(avail.x));
    const int h = std::max(64, int(vp_h));

    if (cell_auto_spin)
        cell_camera.yaw += ImGui::GetIO().DeltaTime * 0.35f;

    VisualSettings vs;
    vs.temperature_min_k = 290.f;
    vs.temperature_max_k = 420.f;
    vs.field_opacity = 0.85f;
    vs.battery_surface_opacity = 0.94f;
    vs.show_gas = false;
    vs.show_combustion = false;
    vs.show_enclosure = false;
    vs.show_interfaces = false;
    vs.show_ports = false;
    vs.show_ruptures = false;
    vs.show_heaters = false;
    vs.show_pads = false;

    if (cell_renderer_ready) {
        cell_preview_tex = cell_preview_renderer.render(
            w, h, cell_preview_scenario, cell_preview_mesh, cell_preview_frame,
            cell_preview_geometry, cell_camera, vs, 0, {}, 0.0);
        cell_preview_w = w;
        cell_preview_h = h;
    }

    const auto vp_origin = ImGui::GetCursorScreenPos();
    const auto input = orbit_viewport(ImTextureID(cell_preview_tex), {float(w), float(h)});
    if (std::abs(input.dx) > 0.f || std::abs(input.dy) > 0.f) {
        cell_auto_spin = false;
        cell_camera.yaw -= input.dx * 0.008f;
        cell_camera.pitch = std::clamp(cell_camera.pitch + input.dy * 0.008f, -1.35f, 1.35f);
    }
    if (std::abs(input.wheel) > 0.f)
        cell_camera.distance = std::clamp(cell_camera.distance * std::exp(-input.wheel * 0.1f), 0.70f, 4.0f);

    // Subtle viewport corner label
    auto* dl = ImGui::GetWindowDrawList();
    dl->AddText({vp_origin.x + 12.f, vp_origin.y + 10.f}, IM_COL32(140, 172, 190, 220),
                "Drag to inspect cell  |  Scroll to zoom");

    // Bottom 2x2 Derived Specs Cards (matching Tungar Cloud Cell Designer)
    ImGui::Spacing();
    if (!ds_preview_error.empty()) {
        ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.14f, 0.05f, 0.05f, 1.f));
        ImGui::BeginChild("ds_err_card", {0, cards_h - 6.f}, true);
        ImGui::TextColored({0.98f, 0.42f, 0.34f, 1.f}, "DATASHEET VALIDATION ISSUE");
        ImGui::TextWrapped("%s", ds_preview_error.c_str());
        ImGui::EndChild();
        ImGui::PopStyleColor();
    } else if (ds_derived_preview.is_object()) {
        const auto& dr = ds_derived_preview;
        const float cw = (ImGui::GetContentRegionAvail().x - 8.f) * 0.5f;
        const float ch = (cards_h - 14.f) * 0.5f;
        auto spec_card = [&](const char* cid, const char* title_s, const char* main_s, const char* sub_s,
                             ImVec4 accent) {
            ImGui::BeginChild(cid, {cw, ch}, true, ImGuiWindowFlags_NoScrollbar);
            ImGui::TextDisabled("%s", title_s);
            ImGui::TextColored(accent, "%s", main_s);
            ImGui::TextDisabled("%s", sub_s);
            ImGui::EndChild();
        };

        const double wh = ds_capacity_ah * ds_nominal_voltage_v;
        char c1_m[64], c1_s[64], c2_m[64], c2_s[64], c3_m[64], c3_s[64], c4_m[64], c4_s[64];
        std::snprintf(c1_m, sizeof(c1_m), "%.1f Ah  |  %.2f V  |  %.1f Wh",
                      ds_capacity_ah, ds_nominal_voltage_v, wh);
        std::snprintf(c1_s, sizeof(c1_s), "R_DC %.2f mOhm  (R0 %.2f mOhm)",
                      dr.value("resistance_dc_mohm", 0.), dr.value("resistance_r0_mohm", 0.));

        std::snprintf(c2_m, sizeof(c2_m), "%.1f g total", ds_mass_g);
        std::snprintf(c2_s, sizeof(c2_s), "Core %.1f g  |  Shell %.1f g  |  Pores %.1f%%",
                      dr.value("contents_mass_g", 0.), dr.value("shell_mass_g", 0.),
                      dr.value("pore_volume_fraction", 0.) * 100.0);

        std::snprintf(c3_m, sizeof(c3_m), "C_th = %.1f J/K", dr.value("heat_capacity_j_per_k", 0.));
        std::snprintf(c3_s, sizeof(c3_s), "Shell: %s (%.2f mm wall)", kShellLabels[skind], ds_wall_mm);

        std::snprintf(c4_m, sizeof(c4_m), "E_elec %.0f kJ  |  E_chem %.0f kJ",
                      dr.value("electrical_energy_kj", 0.), dr.value("chemical_energy_kj", 0.));
        std::snprintf(c4_s, sizeof(c4_s), "Vent opening: %.2f MPa  |  %s",
                      ds_vent_pressure_mpa, ds_active_chem_name.c_str());

        spec_card("card_elec", "ELECTRICAL", c1_m, c1_s, {0.30f, 0.88f, 0.80f, 1.f});
        ImGui::SameLine();
        spec_card("card_mass", "MASS & POROSITY", c2_m, c2_s, {0.88f, 0.92f, 0.95f, 1.f});
        spec_card("card_th", "THERMAL CAPACITY", c3_m, c3_s, {0.38f, 0.78f, 0.95f, 1.f});
        ImGui::SameLine();
        spec_card("card_safe", "ENERGY & VENTING", c4_m, c4_s, {1.00f, 0.67f, 0.30f, 1.f});
    }
}
} // namespace battery::ui
