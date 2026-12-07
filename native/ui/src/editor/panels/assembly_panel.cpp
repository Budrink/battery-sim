#include "editor/editor_internal.hpp"
#include "shared/toolbar.hpp"
#include "shared/form_fields.hpp"
#include "battery_ui/initial_frame.hpp"
#include "battery_native/contracts/experiment_contract.hpp"
#include "battery_native/contracts/experiment_editing.hpp"
#include "battery_native/contracts/enclosure_openings.hpp"
#include "battery_native/scenario_document.hpp"
#include "imgui.h"
#include "misc/cpp/imgui_stdlib.h"
#include <algorithm>
#include <cmath>
#include <limits>
namespace battery::ui {
using J = nlohmann::json;
namespace {
std::array<double, 2> battery_footprint_m(const J& draft, const std::string& battery_id, const J* override_model = nullptr) {
    const J* model = override_model;
    if (!model) {
        for (const auto& b : draft.at("assembly").at("batteries"))
            if (b.at("id") == battery_id)
                for (const auto& m : draft.at("battery_models"))
                    if (m.at("id") == b.at("model_id") && m.at("revision") == b.at("model_revision"))
                        model = &m;
    }
    if (!model || !model->contains("geometry")) return {0.02, 0.02};
    const auto& g = model->at("geometry");
    const auto d = g.at("dimensions_m").get<std::vector<double>>();
    double shell_t = 0.;
    if (model->contains("shell") && model->at("shell").is_object())
        shell_t = model->at("shell").value("thickness_m", 0.);
    if (g.value("kind", "") == "cylinder" && !d.empty()) {
        const double diam = 2. * d[0] + 2. * shell_t;
        return {diam, diam};
    }
    if (d.size() >= 2)
        return {d[0] + 2. * shell_t, d[1] + 2. * shell_t};
    return {0.02, 0.02};
}
} // namespace
ExperimentEditor::Impl::PreviewResult ExperimentEditor::Impl::build_preview_from_draft(const J& draft) {
    PreviewResult result;
    result.compiled = compile_experiment(draft);
    result.scenario = scenario_from_json(result.compiled);
    result.geometry = visual_geometry_from_json(result.compiled, result.scenario);
    result.mesh = build_thermal_mesh(result.scenario);
    result.frame = initial_preview_frame(result.scenario, result.mesh);
    return result;
}
void ExperimentEditor::Impl::start_edit(std::string label,
    std::function<EditResult(const J&)> operation) {
    if (edit_job.valid()) throw std::runtime_error("Wait for the current edit to finish");
    document.commit_changes();
    edit_job_revision = document.revision();
    auto snapshot = document.snapshot();
    edit_source = snapshot;
    edit_job_label = std::move(label);
    catalog_apply_error.clear();
    edit_job = std::async(std::launch::async, [snapshot, operation = std::move(operation)] {
        return operation(*snapshot);
    });
}

void ExperimentEditor::Impl::poll_edit() {
    if (!edit_job.valid() || edit_job.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
    try {
        auto result = edit_job.get();
        if (document.revision() != edit_job_revision || document.has_changes() || document.snapshot() != edit_source) {
            message = "The document changed while the operation was running; result discarded.";
        } else {
            document.replace(std::move(result.draft), edit_job_label);
            document.commit_changes();
            if (result.preview)
                install_preview_result(std::move(*result.preview), document.preview_revision());
            selected = std::move(result.selected);
            const auto& batteries = document.draft.at("assembly").at("batteries");
            if (std::any_of(batteries.begin(), batteries.end(), [&](const J& b) { return b.at("id") == selected; }))
                heater_target = selected;
            case_opening_selection.id.clear();
            message = std::move(result.message);
            catalog_apply_error.clear();
        }
    } catch (const std::exception& e) {
        catalog_apply_error = message = e.what();
    }
    edit_job_label.clear();
    edit_source.reset();
}

void ExperimentEditor::Impl::place_catalog_battery(std::size_t index, const std::vector<double>& position) {
    const auto& presets = battery_catalog.entries();
    const auto& cells = document.draft.at("assembly").at("batteries");
    if (cells.empty()) throw std::runtime_error("The experiment has no battery to use as a template");
    const bool selected_is_cell = std::any_of(cells.begin(), cells.end(),
        [&](const J& b) { return b.at("id") == selected; });
    const std::string source = selected_is_cell ? selected : cells.front().at("id").get<std::string>();
    const bool existing = index == std::numeric_limits<std::size_t>::max();
    if (!existing && index >= presets.size()) throw std::runtime_error("Battery preset is no longer available");
    const J preset = existing ? J() : presets[index].model;
    const std::string label = existing ? "battery" : presets[index].label;
    start_edit("add battery", [source, existing, preset, position, label](const J& draft) {
        auto updated = existing ? duplicate_battery(draft, source)
                                : add_battery_from_preset(draft, preset, source, position);
        if (existing && position.size() == 3)
            updated["assembly"]["batteries"].back()["pose"]["position_m"] = position;
        auto preview = build_preview_from_draft(updated);
        const auto id = updated.at("assembly").at("batteries").back().at("id").get<std::string>();
        return EditResult{std::move(updated), id, "Added " + label + " as " + id + ".", std::move(preview)};
    });
}

void ExperimentEditor::Impl::add_cell_next_to_selected() {
    const auto& presets = battery_catalog.entries();
    const auto& cells = document.draft.at("assembly").at("batteries");
    if (cells.empty()) throw std::runtime_error("The experiment has no battery to use as a template");
    const auto it = std::find_if(cells.begin(), cells.end(),
        [&](const J& b) { return b.at("id") == selected; });
    const auto& anchor = it != cells.end() ? *it : cells.back();
    const auto anchor_id = anchor.at("id").get<std::string>();
    const auto base_pos = anchor.at("pose").at("position_m").get<std::vector<double>>();
    const bool existing = tool_use_existing_model || presets.empty();
    const J* preset_ptr = existing ? nullptr : &presets[catalog_preset_index].model;
    const auto fp = battery_footprint_m(document.draft, anchor_id, preset_ptr);
    const double step_x = std::max(0.005, fp[0] + 0.004);
    const double step_y = std::max(0.005, fp[1] + 0.004);
    auto occupied = [&](double x, double y) {
        for (const auto& b : cells) {
            const auto& p = b.at("pose").at("position_m");
            if (std::abs(p[0].get<double>() - x) < fp[0] * 0.85 &&
                std::abs(p[1].get<double>() - y) < fp[1] * 0.85)
                return true;
        }
        return false;
    };
    std::vector<double> pos = {base_pos[0] + step_x, base_pos[1], base_pos[2]};
    for (int k = 1; k <= 64; ++k) {
        const double cx = base_pos[0] + k * step_x;
        if (!occupied(cx, base_pos[1])) {
            pos = {cx, base_pos[1], base_pos[2]};
            break;
        }
        const double cy = base_pos[1] + k * step_y;
        if (!occupied(base_pos[0], cy)) {
            pos = {base_pos[0], cy, base_pos[2]};
            break;
        }
    }
    place_catalog_battery(existing ? std::numeric_limits<std::size_t>::max() : catalog_preset_index, pos);
}

void ExperimentEditor::Impl::add_battery_grid(int rows, int cols, double gap_mm) {
    rows = std::clamp(rows, 1, 10);
    cols = std::clamp(cols, 1, 10);
    if (rows * cols <= 1) return;
    const auto& presets = battery_catalog.entries();
    const auto& cells = document.draft.at("assembly").at("batteries");
    if (cells.empty()) throw std::runtime_error("The experiment has no battery to use as a template");
    const auto it = std::find_if(cells.begin(), cells.end(),
        [&](const J& b) { return b.at("id") == selected; });
    const auto& anchor = it != cells.end() ? *it : cells.front();
    const auto source = anchor.at("id").get<std::string>();
    const auto origin = anchor.at("pose").at("position_m").get<std::vector<double>>();
    const bool existing = tool_use_existing_model || presets.empty();
    const J preset = existing ? J() : presets[catalog_preset_index].model;
    const auto fp = battery_footprint_m(document.draft, source, existing ? nullptr : &preset);
    const double gap_m = std::max(0.0, gap_mm) * 0.001;
    const double pitch_x = fp[0] + gap_m;
    const double pitch_y = fp[1] + gap_m;
    start_edit("add battery grid", [source, existing, preset, origin, rows, cols, pitch_x, pitch_y](const J& draft) {
        auto updated = draft;
        int added = 0;
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                if (r == 0 && c == 0) continue; // anchor cell occupies (0,0)
                const std::vector<double> pos = {origin[0] + c * pitch_x, origin[1] + r * pitch_y, origin[2]};
                updated = existing ? duplicate_battery(updated, source)
                                   : add_battery_from_preset(updated, preset, source, pos);
                if (existing)
                    updated["assembly"]["batteries"].back()["pose"]["position_m"] = pos;
                ++added;
            }
        }
        auto preview = build_preview_from_draft(updated);
        const auto id = updated.at("assembly").at("batteries").back().at("id").get<std::string>();
        return EditResult{std::move(updated), id,
                          "Added " + std::to_string(added) + " cells (" + std::to_string(rows) + "x" +
                              std::to_string(cols) + " grid). Review contacts and wiring.",
                          std::move(preview)};
    });
}

void ExperimentEditor::Impl::apply_catalog_battery(std::size_t index, const std::string& battery_id) {
    const auto& presets = battery_catalog.entries();
    if (index >= presets.size()) throw std::runtime_error("Battery preset is no longer available");
    const J preset = presets[index].model;
    const auto label = presets[index].label;
    start_edit("apply battery preset", [preset, label, battery_id](const J& draft) {
        auto updated = apply_battery_model_preset(draft, preset, 0, battery_id);
        auto preview = build_preview_from_draft(updated);
        return EditResult{std::move(updated), battery_id, "Applied " + label + " to " + battery_id + ".",
                          std::move(preview)};
    });
}

void ExperimentEditor::Impl::place_heater(const std::string& battery_id) {
    heater_target = battery_id;
    start_edit("add heater", [battery_id](const J& draft) {
        const auto& a = draft.at("assembly");
        const auto it = std::find_if(a.at("batteries").begin(), a.at("batteries").end(),
                                     [&](const J& b) { return b.at("id") == battery_id; });
        if (it == a.at("batteries").end()) throw std::runtime_error("Select a battery for the heater");
        bool cylinder = false;
        for (const auto& m : draft.at("battery_models"))
            if (m.at("id") == it->at("model_id") && m.at("revision") == it->at("model_revision"))
                cylinder = m.at("geometry").value("kind", "") == "cylinder";
        auto updated = add_external_heater(draft, battery_id, cylinder ? "wrap" : "+x", 5., 500.,
                                           5., false, .1, 773.15, 0., true);
        auto preview = build_preview_from_draft(updated);
        const auto id = updated.at("assembly").at("passive_cells").back().at("id").get<std::string>();
        return EditResult{std::move(updated), id, "Heater added on " + battery_id + ".", std::move(preview)};
    });
}

void ExperimentEditor::Impl::draw_toolbox() {
    battery_catalog.ensure_loaded(file_path);
    const auto& presets = battery_catalog.entries();
    if (catalog_preset_index >= presets.size()) catalog_preset_index = 0;
    const char* label = tool_use_existing_model || presets.empty()
                            ? "Clone current battery"
                            : presets[catalog_preset_index].label.c_str();
    ImGui::AlignTextToFramePadding();
    ImGui::TextDisabled("New cell model");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(-1);
    if (ImGui::BeginCombo("##tool-model", label)) {
        if (ImGui::Selectable("Clone current battery", tool_use_existing_model)) tool_use_existing_model = true;
        for (std::size_t i = 0; i < presets.size(); ++i)
            if (ImGui::Selectable(presets[i].label.c_str(), !tool_use_existing_model && catalog_preset_index == i)) {
                catalog_preset_index = i;
                tool_use_existing_model = false;
            }
        ImGui::EndCombo();
    }
    const auto& cells = document.draft.at("assembly").at("batteries");
    const bool has_cells = !cells.empty();
    const bool selected_is_cell = std::any_of(cells.begin(), cells.end(),
        [&](const J& b) { return b.at("id") == selected; });
    const std::string heater_cell = selected_is_cell ? selected
                                    : has_cells      ? cells.front().at("id").get<std::string>()
                                                     : std::string{};
    ImGui::BeginDisabled(edit_job.valid() || !has_cells);
    if (ImGui::Button("+ Add cell")) {
        try { add_cell_next_to_selected(); }
        catch (const std::exception& e) { catalog_apply_error = message = e.what(); }
    }
    if (ImGui::BeginDragDropSource()) {
        const auto index = tool_use_existing_model || presets.empty() ? std::numeric_limits<std::size_t>::max() : catalog_preset_index;
        ImGui::SetDragDropPayload("BATTERY_CATALOG", &index, sizeof(index));
        ImGui::Text("Drop cell: %s", label);
        ImGui::EndDragDropSource();
    }
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Click to add next to selected cell, or drag onto the 3D scene.");
    ImGui::SameLine();
    if (ImGui::Button("+ Grid (NxM)..."))
        add_grid_popup = true;
    ImGui::SameLine();
    if (ImGui::Button("+ Heater")) {
        try { place_heater(heater_cell); }
        catch (const std::exception& e) { catalog_apply_error = message = e.what(); }
    }
    if (ImGui::BeginDragDropSource()) {
        const int marker = 1;
        ImGui::SetDragDropPayload("BATTERY_HEATER", &marker, sizeof(marker));
        ImGui::TextUnformatted("Drop heater onto a cell");
        ImGui::EndDragDropSource();
    }
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Click to attach a heater to %s, or drag onto any cell in 3D.", heater_cell.c_str());
    ImGui::SameLine();
    const bool has_case = !cached_enclosures().empty();
    if (ImGui::Button(has_case ? "Edit case" : "+ Case")) {
        if (has_case) {
            section = EditorSection::Case;
        } else {
            try {
                create_auto_fit_case();
                section = EditorSection::Case;
            } catch (const std::exception& e) {
                catalog_apply_error = message = e.what();
            }
        }
    }
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip(has_case ? "Open Case / openings to edit walls and vent holes."
                                   : "Create a 6-wall case auto-fitted around all batteries (+15 mm).");
    ImGui::EndDisabled();

    // Compact mouse-mode toggle bar for direct 3D scene placement
    ImGui::AlignTextToFramePadding();
    ImGui::TextDisabled("3D click:");
    ImGui::SameLine();
    auto mode_btn = [&](const char* title, int mode) {
        const bool active = placement_tool == mode;
        if (active) {
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4{.14f, .44f, .52f, 1.f});
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4{.18f, .54f, .62f, 1.f});
        }
        if (ImGui::SmallButton(title))
            placement_tool = mode;
        if (active)
            ImGui::PopStyleColor(2);
    };
    mode_btn("Select / Drag", 0);
    ImGui::SameLine();
    mode_btn("Place cell", 1);
    ImGui::SameLine();
    mode_btn("Place heater", 2);

    if (add_grid_popup) {
        add_grid_popup = false;
        ImGui::OpenPopup("Add battery grid");
    }
    if (ImGui::BeginPopupModal("Add battery grid", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::TextWrapped("Creates a grid starting at the selected cell (which stays at row 1, col 1).");
        ImGui::InputInt("Rows (Y)", &grid_rows);
        ImGui::InputInt("Cols (X)", &grid_cols);
        ImGui::InputDouble("Gap between cells [mm]", &grid_gap_mm, 0.5, 2.0, "%.2f");
        grid_rows = std::clamp(grid_rows, 1, 10);
        grid_cols = std::clamp(grid_cols, 1, 10);
        grid_gap_mm = std::max(0.0, grid_gap_mm);
        ImGui::TextDisabled("Will add %d new cell(s).", std::max(0, grid_rows * grid_cols - 1));
        if (ImGui::Button("Create grid") && grid_rows * grid_cols > 1) {
            try { add_battery_grid(grid_rows, grid_cols, grid_gap_mm); }
            catch (const std::exception& e) { catalog_apply_error = message = e.what(); }
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel"))
            ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
    if (!catalog_apply_error.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4{1.f, .38f, .25f, 1.f});
        ImGui::TextWrapped("%s", catalog_apply_error.c_str());
        ImGui::PopStyleColor();
    }
}

void ExperimentEditor::Impl::draw_assembly() {
    auto& a = document.draft["assembly"];
    if (ImGui::CollapsingHeader("Add cells & heaters", ImGuiTreeNodeFlags_DefaultOpen))
        draw_toolbox();
    const std::size_t total_elements = a.at("batteries").size() + (a.contains("passive_cells") ? a.at("passive_cells").size() : 0);
    ImGui::SeparatorText("Selected element");
    if (total_elements > 8) {
        ImGui::SetNextItemWidth(-1);
        ImGui::InputTextWithHint("##element_filter", "Filter elements by ID...", &element_filter);
    } else if (!element_filter.empty()) {
        element_filter.clear();
    }
    if (form::begin_combo("Element", selected.c_str())) {
        for (const auto* key : {"batteries", "passive_cells"})
            if (a.contains(key))
                for (auto& obj : a[key]) {
                    const auto id = obj.at("id").get<std::string>();
                    if (!element_filter.empty() && !form::contains_ci(id, element_filter))
                        continue;
                    if (ImGui::Selectable(id.c_str(), selected == id)) {
                        selected = id;
                        case_opening_selection.id.clear();
                    }
                }
        ImGui::EndCombo();
    }
    const auto selected_battery = std::find_if(a["batteries"].begin(), a["batteries"].end(),
        [&](const J& b) { return b.at("id") == selected; });
    if (selected_battery != a["batteries"].end()) {
        battery_catalog.ensure_loaded(file_path);
        const auto& catalog = battery_catalog.entries();
        const auto current = selected_battery->at("model_id").get<std::string>();
        std::string label = current;
        for (const auto& model : catalog) if (model.id == current) label = model.label;
        ImGui::TextUnformatted("Battery model");
        ImGui::SetNextItemWidth(-1);
        std::size_t next = catalog.size();
        if (ImGui::BeginCombo("##selected-battery-model", label.c_str())) {
            for (std::size_t i = 0; i < catalog.size(); ++i)
                if (ImGui::Selectable(catalog[i].label.c_str(), catalog[i].id == current)) next = i;
            ImGui::EndCombo();
        }
        if (next < catalog.size()) {
            try { apply_catalog_battery(next, selected); return; }
            catch (const std::exception& e) { catalog_apply_error = message = e.what(); }
        }
    }
    ImGui::Separator();
    bool is_battery = false;
    std::string pad_preset;
    for (const auto* key : {"batteries", "passive_cells"})
        if (a.contains(key))
            for (auto& obj : a[key])
                if (obj.at("id") == selected) {
                    is_battery = std::string(key) == "batteries";
                    ImGui::TextWrapped("Object: %s", selected.c_str());
                    if (!is_battery && obj.contains("material_id")) {
                        const std::string material = obj.at("material_id");
                        const auto styles = document.draft.value("metadata", J::object())
                                                .value("visual_materials", J::object());
                        const auto overrides = document.draft.value("metadata", J::object())
                                                   .value("visual_objects", J::object());
                        const auto current =
                            overrides.value(selected, styles.value(material, std::string("unspecified")));
                        if (current == "insulation" || current == "thermal_conductor" ||
                            current == "unspecified") {
                            int kind = current == "insulation" ? 1 : current == "thermal_conductor" ? 2 : 0;
                            if (form::combo("Pad type", &kind,
                                            "Custom\0Insulation (k=0.06)\0Thermal conductor (k=2)\0") &&
                                kind != 0)
                                pad_preset = kind == 1 ? "insulation" : "thermal_conductor";
                            ImGui::TextWrapped("Selected object only. Type sets conductivity and appearance. "
                                               "Heat capacity, damage and contact laws are retained.");
                        }
                    }
                    if (!is_battery && obj.contains("thermal") &&
                        obj["thermal"].contains("conductivity_w_per_m_k")) {
                        auto& k = obj["thermal"]["conductivity_w_per_m_k"];
                        double values[3] = {k[0], k[1], k[2]};
                        ImGui::TextUnformatted("Conductivity XYZ, W/(m K)");
                        ImGui::SetNextItemWidth(-1);
                        if (ImGui::InputScalarN("##conductivity", ImGuiDataType_Double, values, 3, nullptr,
                                                nullptr, "%.6g")) {
                            document.field_changed("conductivity_w_per_m_k");
                            k = {values[0], values[1], values[2]};
                        }
                    }
                    if (obj.contains("pose"))
                        form::vector(obj.at("pose"), "position_m", "Position [mm]", 1000.);
                    if (obj.contains("initial_state"))
                        form::number(obj.at("initial_state"), "temperature_k", "Initial temperature [C]", 1.,
                                     -273.15);
                    if (!is_battery && obj.contains("thermal")) {
                        auto& thermal = obj.at("thermal");
                        form::number(thermal, "heat_capacity_j_per_k", "Element heat capacity [J/K]");
                        form::number(thermal, "initial_temperature_k", "Initial temperature [C]", 1.,
                                     -273.15);
                        form::vector(thermal, "divisions", "Thermal grid divisions", 1., true);
                    }
                    if (!is_battery && obj.contains("geometry"))
                        form::vector(obj.at("geometry"), "dimensions_m", "Dimensions [mm]", 1000.);
                    if (obj.contains("pose") && ImGui::CollapsingHeader("Rotation (advanced)"))
                        form::vector(obj.at("pose"), "orientation_xyzw",
                                     "Orientation quaternion (X, Y, Z, W)");
                    if (obj.contains("initial_state")) {
                        auto& initial = obj.at("initial_state");
                        form::number(initial, "damage_fraction", "Initial damage fraction [0..1]");
                        form::number(initial, "aging_fraction", "Initial aging fraction [0..1]");
                        form::number(initial, "precursor_fraction", "Initial precursor fraction [0..1]");
                        form::number(initial, "charged_fraction", "Initial state of charge [0..1]");
                        if (is_battery) {
                            layer_catalog.ensure_loaded(file_path);
                            ImGui::SeparatorText("Aging transfer (Fresh / C2 / C1)");
                            ImGui::TextWrapped(
                                "Sets aging_fraction from a fixture's aged transfer states. Valve/orifice "
                                "multipliers stay in metadata until a fixture layer is applied.");
                            const char* aging_labels = "Fresh\0C2\0C1\0";
                            form::combo("Transfer state", &aging_state_index, aging_labels);
                            if (ImGui::Button("Apply aging state")) {
                                try {
                                    static const char* names[] = {"Fresh", "C2", "C1"};
                                    nlohmann::json fixture;
                                    const auto& fixtures = layer_catalog.fixtures();
                                    // Prefer the fixture matching the selected catalog cell's model_id.
                                    std::string want_model;
                                    for (const auto& m : document.draft.at("battery_models"))
                                        if (m.at("id") == obj.at("model_id") &&
                                            m.at("revision") == obj.at("model_revision"))
                                            want_model = m.at("id").get<std::string>();
                                    for (const auto& f : fixtures)
                                        if (f.model_id == want_model ||
                                            f.layer.value("model_id", "") == want_model) {
                                            fixture = f.layer;
                                            break;
                                        }
                                    if (fixture.is_null() || fixture.empty())
                                        for (const auto& f : fixtures)
                                            if (f.layer.contains("aging_states")) {
                                                fixture = f.layer;
                                                break;
                                            }
                                    auto updated = apply_aging_transfer_state(
                                        document.draft, selected, names[aging_state_index], fixture);
                                    document.replace(std::move(updated), "aging transfer state");
                                    message = std::string("Aging state ") + names[aging_state_index] +
                                              " applied to " + selected;
                                    return;
                                } catch (const std::exception& e) {
                                    message = e.what();
                                }
                            }
                        }
                    }
                }
    if (!pad_preset.empty()) {
        try {
            document.replace(set_pad_conductivity_preset(document.draft, selected, pad_preset), "pad preset");
            message = "Pad conductivity changed for " + selected + "; preview updates automatically.";
        } catch (const std::exception& e) {
            message = e.what();
        }
        return; // replacing a validated draft invalidates references into the old document
    }
    if (is_battery && draw_battery_shape())
        return; // the validated replacement invalidates references into the old document
    ImGui::BeginDisabled(selected.empty());
    const bool duplicate = ImGui::Button("Duplicate element");
    ImGui::EndDisabled();
    if (duplicate)
        try {
            document.replace(duplicate_element(document.draft, selected), "duplicate element");
            selected = document.draft["assembly"][is_battery ? "batteries" : "passive_cells"].back().at("id");
            message = "Element duplicated. Review its position, contacts and wiring. Battery vents keep "
                      "their explicit destinations.";
            return;
        } catch (const std::exception& e) {
            message = e.what();
        }
    ImGui::TextWrapped("Case gas mesh updates automatically. Solid contacts and electrical wiring are not "
                       "inferred when moving or duplicating objects.");
    ImGui::TextWrapped("Connections and gas transport: Contacts. Global R3 combustion: Gas model / R3.");
}
} // namespace battery::ui
