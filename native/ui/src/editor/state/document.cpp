#include "battery_ui/editor_document.hpp"
#include "battery_native/contracts/experiment_contract.hpp"
#include <algorithm>

namespace battery::ui {
nlohmann::json EditorDocument::compile() const {
    return compile_experiment(draft);
}
void EditorDocument::record(const nlohmann::json& before) {
    ++history_checks_;
    const bool preview_changed = changed_fields_.empty() ||
        std::any_of(changed_fields_.begin(), changed_fields_.end(),
                    [](const auto& field) { return !field.starts_with("run."); });
    changed_fields_.clear();
    if (before == draft)
        return;
    undo_.push_back(before);
    if (undo_.size() > 32)
        undo_.erase(undo_.begin());
    redo_.clear();
    dirty = true;
    snapshot_ = std::make_shared<const nlohmann::json>(draft);
    ++revision_;
    if (preview_changed) ++preview_revision_;
}
void EditorDocument::field_changed(std::string_view field) {
    (void)snapshot(); // captured before the first actual mutation, never every frame
    changed_fields_.emplace(field);
}
void EditorDocument::replace(nlohmann::json next, std::string_view command) {
    field_changed(command);
    draft = std::move(next);
}
bool EditorDocument::commit_changes() {
    if (!has_changes()) return false; // O(1); no document traversal
    const auto before = snapshot();
    const auto previous = revision_;
    record(*before);
    return revision_ != previous;
}
std::shared_ptr<const nlohmann::json> EditorDocument::snapshot() {
    if (!snapshot_)
        snapshot_ = std::make_shared<const nlohmann::json>(draft);
    return snapshot_;
}
void EditorDocument::undo() {
    commit_changes();
    if (undo_.empty())
        return;
    redo_.push_back(draft);
    draft = std::move(undo_.back());
    undo_.pop_back();
    dirty = true;
    snapshot_ = std::make_shared<const nlohmann::json>(draft);
    ++revision_;
    ++preview_revision_;
}
void EditorDocument::redo() {
    commit_changes();
    if (redo_.empty())
        return;
    undo_.push_back(draft);
    draft = std::move(redo_.back());
    redo_.pop_back();
    dirty = true;
    snapshot_ = std::make_shared<const nlohmann::json>(draft);
    ++revision_;
    ++preview_revision_;
}
} // namespace battery::ui
