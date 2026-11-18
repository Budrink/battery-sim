#include "editor/editor_internal.hpp"
#include "shared/toolbar.hpp"
#include "shared/form_fields.hpp"
#include "battery_native/contracts/experiment_contract.hpp"
#include "battery_native/contracts/experiment_editing.hpp"
#include "battery_native/contracts/enclosure_openings.hpp"
#include "imgui.h"
#include "misc/cpp/imgui_stdlib.h"
#include <algorithm>
#include <cmath>
namespace battery::ui {
using J = nlohmann::json;
void ExperimentEditor::Impl::draw_browser() {
    if (!browser)
        return;
    if (!files.loaded()) files.refresh(".");
    ImGui::SetNextWindowSize({650, 500}, ImGuiCond_FirstUseEver);
    if (ImGui::Begin("Import experiment JSON", &browser)) {
        ImGui::TextWrapped(
            "Select a complete experiment. Companion .editor.json files only store the view and are hidden.");
        ImGui::TextWrapped("%s", files.path().string().c_str());
        if (ImGui::Button("Parent folder"))
            files.refresh(files.path().parent_path());
        ImGui::SameLine();
        if (ImGui::Button("Refresh files")) files.refresh(files.path());
        ImGui::BeginChild("files", {0, 0}, true);
            for (const auto& entry : files.entries()) {
                if (ImGui::Selectable(entry.label.c_str())) {
                    if (entry.directory)
                        files.refresh(entry.path);
                    else {
                        file_path = entry.path.string();
                        import_requested = true;
                        browser = false;
                    }
                    break;
                }
            }
        if (!files.error().empty()) ImGui::TextWrapped("%s", files.error().c_str());
        ImGui::EndChild();
    }
    ImGui::End();
}
} // namespace battery::ui
