#include "editor/editor_internal.hpp"
#include "editor/forms/model_properties.hpp"
#include "battery_native/contracts/experiment_editing.hpp"
#include "imgui.h"
#include "shared/form_fields.hpp"
#include <algorithm>
#include <cmath>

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
    ImGui::SeparatorText("Ready-made battery catalog");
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
        const bool apply_slot = ImGui::Button("Use in model slot");
        ImGui::SameLine();
        ImGui::BeginDisabled(!selected_is_battery);
        const bool apply_one = ImGui::Button("Use for selected cell");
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

    layer_catalog.ensure_loaded(file_path);
    if (ImGui::CollapsingHeader("Law stack (advanced: base -> chemistry -> fixture)")) {
    ImGui::TextWrapped("Optional research layers flatten onto a catalog base (or the active model). "
                       "Fixture coefficients are not universal material.");
    if (!layer_catalog.error().empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4{1, .6f, .3f, 1});
        ImGui::TextWrapped("%s", layer_catalog.error().c_str());
        ImGui::PopStyleColor();
    }
    const auto& chem_layers = layer_catalog.chemistry();
    const auto& fixture_layers = layer_catalog.fixtures();
    if (law_chemistry_index > chem_layers.size())
        law_chemistry_index = 0;
    if (law_fixture_index > fixture_layers.size())
        law_fixture_index = 0;
    const char* chem_label =
        law_chemistry_index == 0 ? "(none)" : chem_layers[law_chemistry_index - 1].label.c_str();
    ImGui::SetNextItemWidth(-1);
    if (ImGui::BeginCombo("##law_chemistry", chem_label)) {
        if (ImGui::Selectable("(none)", law_chemistry_index == 0))
            law_chemistry_index = 0;
        for (std::size_t i = 0; i < chem_layers.size(); ++i) {
            ImGui::PushID(static_cast<int>(i));
            if (ImGui::Selectable(chem_layers[i].label.c_str(), law_chemistry_index == i + 1))
                law_chemistry_index = i + 1;
            ImGui::PopID();
        }
        ImGui::EndCombo();
    }
    if (law_chemistry_index > 0)
        ImGui::TextWrapped("%s", chem_layers[law_chemistry_index - 1].summary.c_str());
    const char* fix_label =
        law_fixture_index == 0 ? "(none)" : fixture_layers[law_fixture_index - 1].label.c_str();
    ImGui::SetNextItemWidth(-1);
    if (ImGui::BeginCombo("##law_fixture", fix_label)) {
        if (ImGui::Selectable("(none)", law_fixture_index == 0))
            law_fixture_index = 0;
        for (std::size_t i = 0; i < fixture_layers.size(); ++i) {
            ImGui::PushID(static_cast<int>(1000 + i));
            if (ImGui::Selectable(fixture_layers[i].label.c_str(), law_fixture_index == i + 1))
                law_fixture_index = i + 1;
            ImGui::PopID();
        }
        ImGui::EndCombo();
    }
    if (law_fixture_index > 0)
        ImGui::TextWrapped("%s", fixture_layers[law_fixture_index - 1].summary.c_str());
    const bool has_layers = law_chemistry_index > 0 || law_fixture_index > 0;
    ImGui::BeginDisabled(!has_layers);
    const bool apply_layers_slot = ImGui::Button("Apply to slot");
    ImGui::SameLine();
    const bool selected_is_battery_for_layers = std::any_of(
        batteries.begin(), batteries.end(), [&](const auto& b) { return b.at("id") == selected; });
    ImGui::BeginDisabled(!selected_is_battery_for_layers);
    const bool apply_layers_one = ImGui::Button("Apply to selected cell");
    ImGui::EndDisabled();
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (ImGui::SmallButton("Refresh layers"))
        layer_catalog.refresh(LayerCatalog::resolve_default_path(file_path));
    if (apply_layers_slot || apply_layers_one) {
        try {
            nlohmann::json base;
            if (!presets.empty())
                base = presets[catalog_preset_index].model;
            nlohmann::json chem;
            nlohmann::json fixture;
            if (law_chemistry_index > 0)
                chem = chem_layers[law_chemistry_index - 1].layer;
            if (law_fixture_index > 0)
                fixture = fixture_layers[law_fixture_index - 1].layer;
            const std::string target_bid = apply_layers_one ? selected : std::string{};
            auto updated =
                apply_law_layers(document.draft, base, chem, fixture, model_index, target_bid);
            document.replace(std::move(updated), "apply law stack");
            model_edits.synchronize(document.draft);
            law_apply_error.clear();
            message = "Law stack applied" +
                      (apply_layers_one ? (" to " + selected + ".") : " to active model slot.");
            return;
        } catch (const std::exception& e) {
            law_apply_error = e.what();
        }
    }
    if (!law_apply_error.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4{1, .45f, .3f, 1});
        ImGui::TextWrapped("Law stack rejected: %s", law_apply_error.c_str());
        ImGui::PopStyleColor();
    }
    }

    const auto title = [](const nlohmann::json& m) {
        return m.at("id").get<std::string>() + " / revision " + m.at("revision").get<std::string>();
    };
    ImGui::SeparatorText("Battery material: R1 / R2");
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
} // namespace battery::ui
