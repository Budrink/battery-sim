#include "editor/editor_internal.hpp"
#include "shared/toolbar.hpp"
#include "shared/form_fields.hpp"
#include <algorithm>

namespace battery::ui {
void ExperimentEditor::draw() {
    if (!open)
        return;
    auto& p = *impl_;
    p.poll_edit();
    form::FieldChanges fields([&](std::string_view field) { p.document.field_changed(field); });
    if (ImGui::IsKeyPressed(ImGuiKey_Escape)) {
        if (p.place_case_opening) {
            p.place_case_opening = false;
            p.case_opening_error.clear();
        }
        if (p.placement_tool != 0)
            p.placement_tool = 0;
    }
    // This fills its OWN native editor window, never floats over the simulation.
    const auto* viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(viewport->WorkPos);
    ImGui::SetNextWindowSize(viewport->WorkSize);
    ImGui::Begin("Experiment editor", nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
                     ImGuiWindowFlags_NoBringToFrontOnFocus);

    auto action = [&](auto fn) {
        try {
            fn();
        } catch (const std::exception& e) {
            p.message = p.stop_requested
                ? std::string("Simulation NOT started; previous run will be released. ") + e.what()
                : e.what();
        }
    };
    auto pending = [&] {
        return p.model_edits.pending() || p.shell_dirty || p.enclosure_dirty || p.shape_dirty ||
               p.opening_dirty;
    };
    auto finish_input = [&] {
        p.commit_editor_changes(true);
        if (pending())
            throw std::runtime_error("Correct the marked input or discard it before saving/running.");
    };
    ImGui::BeginChild("editor toolbar", {0, 0}, ImGuiChildFlags_AutoResizeY,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    ImGui::TextUnformatted("EXPERIMENT");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(std::max(140.f, ImGui::GetContentRegionAvail().x - 175));
    ImGui::InputText("##path", &p.file_path); // typing a path never imports it implicitly
    ImGui::SameLine();
    if (toolbar_button("Browse")) {
        p.files.refresh(p.files.path());
        p.browser = true;
    }
    if (toolbar_button("Import"))
        p.import_requested = true;
    ImGui::NewLine();
    if (p.import_requested) {
        p.import_requested = false;
        if (p.document.dirty || pending())
            ImGui::OpenPopup("Replace editor draft?");
        else
            try_load(p.file_path);
    }
    if (ImGui::BeginPopupModal("Replace editor draft?", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::TextWrapped("Unsaved edits are replaced only if the new file imports successfully.");
        if (ImGui::Button("Import file")) {
            try_load(p.file_path);
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel"))
            ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
    if (p.document.draft.is_null()) {
        ImGui::TextWrapped("Start a laboratory experiment, then place cells and heaters. No hand-written JSON "
                           "required for a live demo.");
        if (ImGui::Button("New lab cell"))
            p.begin_new_laboratory(false);
        ImGui::SameLine();
        if (ImGui::Button("Demo: cell + heater"))
            p.begin_new_laboratory(true);
        ImGui::TextWrapped("%s", p.message.c_str());
        ImGui::EndChild();
        ImGui::End();
        p.draw_browser();
        return;
    }
    if (p.sidecar_saved_yaw != p.camera.yaw || p.sidecar_saved_pitch != p.camera.pitch ||
        p.sidecar_saved_dist != p.camera.distance || p.sidecar_saved_selected != p.selected) {
        p.document.sidecar["layout"]["preview_orbit"] = {
            {"yaw_rad", p.camera.yaw}, {"pitch_rad", p.camera.pitch}, {"distance_scale", p.camera.distance}};
        p.document.sidecar["layout"]["selected_object"] = p.selected;
        p.sidecar_saved_yaw = p.camera.yaw;
        p.sidecar_saved_pitch = p.camera.pitch;
        p.sidecar_saved_dist = p.camera.distance;
        p.sidecar_saved_selected = p.selected;
    }
    auto do_save = [&] {
        action([&] {
            finish_input();
            (void)p.document.compile();
            if (std::filesystem::exists(p.file_path) && std::filesystem::path(p.file_path) != p.document.path)
                ImGui::OpenPopup("Overwrite file?");
            else {
                p.document.save(p.file_path);
                p.message = "Experiment and editor view saved.";
            }
        });
    };
    const auto& io = ImGui::GetIO();
    const bool shortcuts_ok = ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows) &&
                              !io.WantTextInput && !ImGui::IsAnyItemActive() &&
                              !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel);
    if (shortcuts_ok && io.KeyCtrl) {
        if (ImGui::IsKeyPressed(ImGuiKey_Z, false)) {
            if (io.KeyShift) p.document.redo();
            else p.document.undo();
        } else if (ImGui::IsKeyPressed(ImGuiKey_Y, false)) {
            p.document.redo();
        } else if (ImGui::IsKeyPressed(ImGuiKey_S, false) && !p.edit_job.valid()) {
            do_save();
        }
    }
    ImGui::BeginDisabled(p.edit_job.valid());
    if (toolbar_button("Save"))
        do_save();
    if (toolbar_button("Save As...")) {
        p.save_as_path = p.file_path;
        p.save_as_popup = true;
    }
    ImGui::EndDisabled();
    if (p.save_as_popup) {
        p.save_as_popup = false;
        ImGui::OpenPopup("Save experiment as...");
    }
    if (ImGui::BeginPopupModal("Save experiment as...", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::TextUnformatted("Destination JSON path:");
        ImGui::SetNextItemWidth(460);
        ImGui::InputText("##save_as_path", &p.save_as_path);
        if (ImGui::Button("Save file")) {
            p.file_path = p.save_as_path;
            action([&] {
                finish_input();
                (void)p.document.compile();
                p.document.save(p.file_path);
                p.message = "Saved as " + p.file_path;
            });
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel"))
            ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
    if (toolbar_button("New lab")) {
        if (p.document.dirty || pending()) ImGui::OpenPopup("Create new laboratory?");
        else p.begin_new_laboratory(false);
    }
    if (ImGui::BeginPopupModal("Create new laboratory?", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::TextWrapped("Replace the unsaved editor draft with a new laboratory?");
        if (ImGui::Button("Create")) {
            p.begin_new_laboratory(false);
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel")) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
    if (ImGui::BeginPopupModal("Overwrite file?", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::TextWrapped("%s already exists.", p.file_path.c_str());
        if (ImGui::Button("Overwrite")) {
            action([&] {
                finish_input();
                p.document.save(p.file_path);
            });
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel"))
            ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
    ImGui::BeginDisabled(!p.document.can_undo());
    if (toolbar_button("Undo"))
        p.document.undo();
    ImGui::EndDisabled();
    ImGui::BeginDisabled(!p.document.can_redo());
    if (toolbar_button("Redo"))
        p.document.redo();
    ImGui::EndDisabled();
    ImGui::BeginDisabled(p.selected.empty() && p.case_opening_selection.id.empty());
    if (toolbar_button_accent("Delete selected", {.38f, .14f, .14f, 1}, {.55f, .18f, .18f, 1}, {.68f, .20f, .20f, 1})) {
        p.delete_selected();
        p.commit_editor_changes();
    }
    ImGui::EndDisabled();
    if (toolbar_button("Check"))
        action([&] {
            finish_input();
            (void)p.document.compile();
            p.message = "Contract valid. Preview also validates the computational mesh.";
        });
    ImGui::BeginDisabled(p.edit_job.valid() || p.preview_job.valid());
    if (toolbar_button_accent("Run simulation", {.10f, .42f, .34f, 1}, {.14f, .54f, .44f, 1}, {.12f, .64f, .50f, 1}))
        request_run();
    ImGui::EndDisabled();
    if (toolbar_button("Simulation window")) {
        open = false;
        viewer_focus_requested = true;
    }
    ImGui::TextColored(p.document.dirty ? ImVec4{1.f, .76f, .28f, 1} : ImVec4{.3f, .9f, .8f, 1},
                       "%s", p.document.dirty ? "Modified" : "Saved");
    if (p.edit_job.valid()) {
        ImGui::SameLine();
        ImGui::TextColored({1.f, .7f, .25f, 1.f}, "Applying: %s...", p.edit_job_label.c_str());
    }
    if (!p.message.empty())
        ImGui::TextWrapped("%s", p.message.c_str());
    if (!p.import_error.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4{1, .45f, .3f, 1});
        ImGui::TextWrapped("%s", p.import_error.c_str());
        ImGui::PopStyleColor();
    }
    if (pending()) {
        ImGui::TextWrapped(
            "Unapplied input: last valid values remain in the preview. Correct the marked fields.");
        for (const auto& [panel, error] : p.panel_errors) {
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4{1, .45f, .3f, 1});
            ImGui::TextWrapped("%s: %s", panel.c_str(), error.c_str());
            ImGui::PopStyleColor();
        }
        for (const auto& error : p.model_edits.errors()) {
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4{1, .45f, .3f, 1});
            ImGui::TextWrapped("NOT APPLIED: %s", error.c_str());
            ImGui::PopStyleColor();
        }
        if (ImGui::Button("Discard unapplied input")) {
            p.model_edits.clear();
            p.shell_dirty = p.enclosure_dirty = p.shape_dirty = p.opening_dirty = false;
            p.case_opening_selection.source = nullptr;
            p.shell_source = p.shape_source = p.enclosure_source = nullptr;
            p.enclosure_properties = nullptr;
            p.panel_attempt = nullptr;
            p.panel_errors.clear();
        }
    }
    if (!p.preview_error.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4{1, .45f, .3f, 1});
        ImGui::TextWrapped("PREVIEW NOT UPDATED: %s", p.preview_error.c_str());
        ImGui::TextWrapped("The last valid scene is shown. Correct the marked input or Undo.");
        ImGui::PopStyleColor();
    }
    ImGui::EndChild();
    if (p.stop_requested) {
        ImGui::End();
        return; // let the application release the old solver before any preview rebuild
    }
    ImGui::Separator();
    ImGui::BeginChild("section navigation", {205, 0}, true);
    const auto& assembly_ref = p.document.draft.at("assembly");
    const int n_cells = int(assembly_ref.at("batteries").size());
    const int n_models = int(p.document.draft.at("battery_models").size());
    const int n_heaters = int(p.document.draft.at("conditions").at("heating_protocols").size());
    const int n_contacts = int(assembly_ref.at("interfaces").size());
    auto nav_item = [&](EditorSection sec, int badge = -1) {
        const int i = int(sec);
        ImGui::PushID(i);
        std::string label = editor_sections[i].title;
        if (badge >= 0) label += " (" + std::to_string(badge) + ")";
        if (ImGui::Selectable(label.c_str(), p.section == sec, 0, {0, 28})) {
            p.commit_editor_changes();
            p.section = sec;
        }
        ImGui::PopID();
    };
    form::hint("SCENE");
    nav_item(EditorSection::Assembly, n_cells);
    nav_item(EditorSection::Heating, n_heaters);
    nav_item(EditorSection::Circuit);
    nav_item(EditorSection::Contacts, n_contacts);
    ImGui::Spacing();
    form::hint("PHYSICS & MATERIALS");
    nav_item(EditorSection::Models, n_models);
    nav_item(EditorSection::GasModel);
    nav_item(EditorSection::Shell);
    nav_item(EditorSection::Case);
    ImGui::Spacing();
    form::hint("RUN & TOOLS");
    nav_item(EditorSection::Run);
    nav_item(EditorSection::Preview);
    nav_item(EditorSection::Reference);
    ImGui::Separator();
    ImGui::Checkbox("Side preview", &p.show_preview);
    ImGui::EndChild();
    ImGui::SameLine();
    const float width = ImGui::GetContentRegionAvail().x;
    const bool preview_page = p.section == EditorSection::Preview;
    const bool split = p.show_preview && width >= 950 && !preview_page && p.section != EditorSection::Reference;
    ImGui::BeginChild("section content", {split ? width * .52f : 0.f, 0}, true);
    const auto& info = editor_sections[int(p.section)];
    ImGui::TextWrapped("%s", info.title);
    ImGui::TextWrapped("%s", info.description);
    ImGui::Separator();
    switch (p.section) {
    case EditorSection::Assembly:
        p.draw_assembly();
        break;
    case EditorSection::Circuit:
        p.draw_circuit();
        break;
    case EditorSection::Contacts:
        p.draw_connections();
        break;
    case EditorSection::Heating:
        p.draw_heating();
        break;
    case EditorSection::Models:
        p.draw_models();
        break;
    case EditorSection::GasModel:
        p.draw_gas_model();
        break;
    case EditorSection::Shell:
        p.draw_shell();
        break;
    case EditorSection::Case:
        p.draw_enclosure();
        break;
    case EditorSection::Run:
        p.draw_run_settings();
        break;
    case EditorSection::Preview:
        p.update_preview();
        p.draw_preview();
        break;
    case EditorSection::Reference:
        p.draw_reference();
        break;
    }
    ImGui::EndChild();
    if (!ImGui::IsAnyItemActive()) {
        p.commit_editor_changes();
        // Validation feedback must remain visible even with Side preview hidden.
        p.update_preview();
    }
    if (split) {
        ImGui::SameLine();
        ImGui::BeginChild("preview", {0, 0}, true);
        if (p.section == EditorSection::Models) {
            p.draw_cell_designer_preview();
        } else {
            p.update_preview();
            p.draw_preview();
        }
        ImGui::EndChild();
    }
    if ((!p.selected.empty() || !p.case_opening_selection.id.empty()) &&
        ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows) && !ImGui::GetIO().WantTextInput &&
        !ImGui::IsAnyItemActive() &&
        !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel) &&
        ImGui::IsKeyPressed(ImGuiKey_Delete, false))
        p.delete_selected();
    p.document.commit_changes();
    ImGui::End();
    p.draw_browser();
}
} // namespace battery::ui
