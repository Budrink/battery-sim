#pragma once
#include <nlohmann/json.hpp>
#include <filesystem>
#include <string>
#include <vector>
#include <memory>
#include <cstdint>
#include <set>
#include <string_view>
namespace battery::ui {
class EditorDocument {
  public:
    nlohmann::json draft, sidecar;
    std::filesystem::path path;
    bool dirty = false;
    void load(const std::filesystem::path&);
    void save(const std::filesystem::path&);
    nlohmann::json compile() const;
    void record(const nlohmann::json& before);
    // Call before a field mutation, or use replace for structural commands.
    void field_changed(std::string_view field);
    void replace(nlohmann::json next, std::string_view command);
    bool commit_changes();
    bool has_changes() const { return !changed_fields_.empty(); }
    const std::set<std::string>& changed_fields() const { return changed_fields_; }
    void undo();
    void redo();
    bool can_undo() const { return !undo_.empty(); }
    bool can_redo() const { return !redo_.empty(); }
    // Immutable revision reused by idle frames; clone only after a real edit.
    std::shared_ptr<const nlohmann::json> snapshot();
    std::uint64_t revision() const { return revision_; }
    std::uint64_t preview_revision() const { return preview_revision_; }
    std::uint64_t history_checks() const { return history_checks_; }

  private:
    std::vector<nlohmann::json> undo_, redo_;
    std::shared_ptr<const nlohmann::json> snapshot_;
    std::uint64_t revision_ = 0;
    std::uint64_t preview_revision_ = 0;
    std::uint64_t history_checks_ = 0;
    std::set<std::string> changed_fields_;
};
} // namespace battery::ui
