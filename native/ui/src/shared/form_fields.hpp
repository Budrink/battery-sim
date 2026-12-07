#pragma once
#include "imgui.h"
#include "misc/cpp/imgui_stdlib.h"
#include "editor/help/parameter_catalog.hpp"
#include "shared/field_changes.hpp"
#include <nlohmann/json.hpp>
#include <cmath>
#include <algorithm>
#include <string>
#include <string_view>
#include <map>
#include <cstdarg>

namespace battery::ui::form {
using J = nlohmann::json;
inline void caption(const char* label, const char* key = nullptr) {
    ImGui::TextWrapped("%s", label);
    if (const auto* help = parameter_help(key ? key : label); help && ImGui::IsItemHovered()) {
        ImGui::BeginTooltip();
        ImGui::PushTextWrapPos(ImGui::GetFontSize() * 32);
        ImGui::TextUnformatted(help->explanation);
        ImGui::PopTextWrapPos();
        ImGui::EndTooltip();
    }
}
inline bool text_input(const char* label, std::string* value, const char* key = nullptr) {
    caption(label, key);
    ImGui::SetNextItemWidth(-1);
    const bool edited = ImGui::InputText((std::string("##") + label).c_str(), value);
    if (edited) changed(key ? key : label);
    return edited;
}
inline bool begin_combo(const char* label, const char* preview) {
    caption(label);
    ImGui::SetNextItemWidth(-1);
    return ImGui::BeginCombo((std::string("##") + label).c_str(), preview);
}
inline bool combo(const char* label, int* value, const char* choices) {
    caption(label);
    ImGui::SetNextItemWidth(-1);
    const bool edited = ImGui::Combo((std::string("##") + label).c_str(), value, choices);
    return edited;
}
inline void hint(const char* format, ...) {
    ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
    va_list args;
    va_start(args, format);
    ImGui::TextWrappedV(format, args);
    va_end(args);
    ImGui::PopStyleColor();
}
inline bool input(const char* label, double* value, const char* format = "%.8g", const char* key = nullptr) {
    caption(label, key);
    ImGui::SetNextItemWidth(-1);
    const bool edited = ImGui::InputDouble((std::string("##") + label).c_str(), value, 0, 0, format);
    if (edited) changed(key ? key : label);
    return edited;
}
inline bool number(J& object, const char* key, const char* label, double scale = 1., double offset = 0.) {
    if (!object.contains(key) || !object.at(key).is_number())
        return false;
    ImGui::PushID(key);
    caption(label, key);
    ImGui::SetNextItemWidth(-1);
    double value = object.at(key).get<double>() * scale + offset;
    const bool changed = ImGui::InputDouble("##value", &value, 0, 0, "%.8g") && std::isfinite(value);
    if (changed) {
        form::changed(key);
        object[key] = (value - offset) / scale;
    }
    ImGui::PopID();
    return changed;
}
inline void text(J& object, const char* key, const char* label) {
    if (!object.contains(key) || !object.at(key).is_string())
        return;
    ImGui::PushID(key);
    caption(label, key);
    ImGui::SetNextItemWidth(-1);
    auto value = object.at(key).get<std::string>();
    if (ImGui::InputText("##value", &value)) {
        changed(key);
        object[key] = value;
    }
    ImGui::PopID();
}
inline void integer(J& object, const char* key, const char* label) {
    if (!object.contains(key) || !object.at(key).is_number_integer())
        return;
    ImGui::PushID(key);
    caption(label, key);
    ImGui::SetNextItemWidth(-1);
    int value = object.at(key);
    if (ImGui::InputInt("##value", &value)) {
        changed(key);
        object[key] = value;
    }
    ImGui::PopID();
}
inline bool contains_ci(std::string_view haystack, std::string_view needle) {
    if (needle.empty()) return true;
    auto lower = [](unsigned char c) { return (c >= 'A' && c <= 'Z') ? char(c + ('a' - 'A')) : char(c); };
    if (needle.size() > haystack.size()) return false;
    for (std::size_t i = 0; i + needle.size() <= haystack.size(); ++i) {
        bool match = true;
        for (std::size_t j = 0; j < needle.size(); ++j)
            if (lower(static_cast<unsigned char>(haystack[i + j])) != lower(static_cast<unsigned char>(needle[j]))) {
                match = false;
                break;
            }
        if (match) return true;
    }
    return false;
}
inline void vector(J& object, const char* key, const char* label, double scale = 1., bool integral = false) {
    if (!object.contains(key) || !object.at(key).is_array())
        return;
    const auto n = object.at(key).size();
    if (n == 0) return;
    ImGui::PushID(key);
    caption(label, key);
    const int cols = static_cast<int>(std::min<std::size_t>(n, 4));
    if (ImGui::BeginTable("##vec", cols, ImGuiTableFlags_SizingStretchSame)) {
        ImGui::TableNextRow();
        static const char* axis_names[] = {"X", "Y", "Z", "W"};
        for (std::size_t i = 0; i < n; ++i) {
            ImGui::TableSetColumnIndex(static_cast<int>(i % cols));
            ImGui::PushID(int(i));
            ImGui::AlignTextToFramePadding();
            ImGui::TextDisabled("%s", i < 4 ? axis_names[i] : "#");
            ImGui::SameLine(0.f, 4.f);
            ImGui::SetNextItemWidth(-1);
            if (integral) {
                int v = object[key][i].get<int>();
                if (ImGui::InputInt("##value", &v, 0, 0)) {
                    changed(key);
                    object[key][i] = v;
                }
            } else {
                double v = object[key][i].get<double>() * scale;
                if (ImGui::InputDouble("##value", &v, 0, 0, "%.8g") && std::isfinite(v)) {
                    changed(key);
                    object[key][i] = v / scale;
                }
            }
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    ImGui::PopID();
}
// One record at a time, not hundreds of expandable JSON children. Selection is
// UI-only state; viewing an empty/missing section never modifies the document.
inline J* record(const char* label, J& records, const char* id_key = "id") {
    if (!records.is_array() || records.empty()) {
        ImGui::TextWrapped("%s: none", label);
        return nullptr;
    }
    const ImGuiID id = ImGui::GetID(label);
    auto* storage = ImGui::GetStateStorage();
    int selected = std::clamp(storage->GetInt(id, 0), 0, int(records.size()) - 1);
    auto name = [&](int i) { return records[i].value(id_key, std::string("Item ") + std::to_string(i + 1)); };
    ImGui::TextWrapped("%s (%d)", label, int(records.size()));
    static std::map<ImGuiID, std::string> filters;
    std::string& filter = filters[id];
    if (records.size() > 8) {
        ImGui::SetNextItemWidth(-1);
        ImGui::InputTextWithHint((std::string("##filter_") + label).c_str(), "Filter by name...", &filter);
    } else if (!filter.empty()) {
        filter.clear();
    }
    ImGui::SetNextItemWidth(-1);
    if (ImGui::BeginCombo((std::string("##") + label).c_str(), name(selected).c_str())) {
        int shown = 0;
        for (int i = 0; i < int(records.size()); ++i) {
            const auto item_name = name(i);
            if (!filter.empty() && !contains_ci(item_name, filter))
                continue;
            ++shown;
            ImGui::PushID(i);
            if (ImGui::Selectable(item_name.c_str(), i == selected)) {
                selected = i;
                storage->SetInt(id, i);
            }
            ImGui::PopID();
        }
        if (shown == 0)
            ImGui::TextDisabled("No matches for '%s'", filter.c_str());
        ImGui::EndCombo();
    }
    return &records[selected];
}
} // namespace battery::ui::form
