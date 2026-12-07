#include "editor/editor_internal.hpp"
#include "battery_native/contracts/experiment_editing.hpp"
#include "imgui.h"
#include "shared/form_fields.hpp"
#include <cmath>

namespace battery::ui {
bool ExperimentEditor::Impl::draw_battery_shape() {
    form::FieldChanges fields({}); // isolated dimensions, committed by their validated command
    const auto& batteries = document.draft.at("assembly").at("batteries");
    const nlohmann::json* geometry = nullptr;
    for (const auto& b : batteries)
        if (b.at("id") == selected)
            for (const auto& model : document.draft.at("battery_models"))
                if (model.at("id") == b.at("model_id") && model.at("revision") == b.at("model_revision"))
                    geometry = &model.at("geometry");
    if (!geometry)
        return false;
    if (shape_owner != selected || shape_source != *geometry) {
        if (shape_dirty) {
            commit_panel_edits();
            if (shape_dirty)
                ImGui::TextWrapped("Correct or discard pending dimensions before changing battery.");
            return false;
        }
        shape_owner = selected;
        shape_source = *geometry;
        const auto kind = geometry->at("kind").get<std::string>();
        shape_kind = kind == "cylinder" ? 1 : kind == "pouch" ? 2 : 0;
        const auto d = geometry->at("dimensions_m").get<std::vector<double>>();
        shape_dimensions_mm[0] = 1000 * d[0] * (shape_kind == 1 ? 2 : 1);
        shape_dimensions_mm[1] = 1000 * d[1];
        shape_dimensions_mm[2] = shape_kind == 1 ? 0 : 1000 * d[2];
    }
    ImGui::SeparatorText("Battery shape / contents dimensions");
    const int old_kind = shape_kind;
    bool changed = form::combo("Shape", &shape_kind, "Prism\0Cylinder\0Pouch\0");
    if (changed) {
        const double root_pi = std::sqrt(std::acos(-1.));
        if (old_kind != 1 && shape_kind == 1) {
            const double diameter =
                2 * std::sqrt(std::abs(shape_dimensions_mm[0] * shape_dimensions_mm[1])) / root_pi;
            shape_dimensions_mm[0] = diameter;
            shape_dimensions_mm[1] = shape_dimensions_mm[2];
        } else if (old_kind == 1 && shape_kind != 1) {
            shape_dimensions_mm[2] = shape_dimensions_mm[1];
            shape_dimensions_mm[0] *= root_pi / 2;
            shape_dimensions_mm[1] = shape_dimensions_mm[0];
        }
        // Prism ↔ pouch keeps XYZ; only the kind tag changes.
    }
    const bool cyl = shape_kind == 1;
    ImGui::SetNextItemWidth(160);
    changed |= form::input(cyl                    ? "Diameter mm"
                           : shape_kind == 2      ? "Thickness X mm"
                                                  : "Width X mm",
                           &shape_dimensions_mm[0], "%.3f");
    ImGui::SetNextItemWidth(160);
    changed |= form::input(cyl                    ? "Height Z mm"
                           : shape_kind == 2      ? "Width Y mm"
                                                  : "Length Y mm",
                           &shape_dimensions_mm[1], "%.3f");
    if (!cyl) {
        ImGui::SetNextItemWidth(160);
        changed |= form::input("Height Z mm", &shape_dimensions_mm[2], "%.3f");
    }
    ImGui::TextWrapped("Selected battery only. Dimensions exclude the shell. Mass and total heat capacity "
                       "are retained; review them and external contacts after resizing.");
    if (cyl) {
        const bool proxy=document.draft.at("numerics").at("batteries").at(selected).contains("geometry_approximation");
        ImGui::TextWrapped(proxy ? "Legacy equal-volume prism mesh. Cylinder rendering only; a physical mesh requires explicit gas/contact remapping."
                                : "Physical cylindrical mesh: radial / angular / axial sectors. Shell areas and pore volumes follow the curved geometry.");
    } else if (shape_kind == 2) {
        ImGui::TextWrapped("Pouch uses the same axis-aligned thermal mesh as a prism; the kind tag is for "
                           "presentation and packaging metadata.");
    }
    shape_dirty |= changed;
    return false; // the editor commits validated dimensions after leaving the field
}
} // namespace battery::ui
