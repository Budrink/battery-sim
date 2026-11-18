#pragma once
#include <filesystem>
#include <algorithm>
#include <string>
#include <vector>

namespace battery::ui {
// File-picker view model. Only navigation/open/Refresh reads the filesystem;
// drawing the cached entries (including labels and errors) is memory-only.
class ExperimentFiles {
  public:
    struct Entry { std::filesystem::path path; std::string label; bool directory; };
    void refresh(std::filesystem::path folder) {
        loaded_ = true;
        entries_.clear(); error_.clear();
        try {
            path_ = std::filesystem::absolute(folder).lexically_normal();
            for (const auto& entry : std::filesystem::directory_iterator(path_)) {
                const bool directory = entry.is_directory();
                const auto name = entry.path().filename().string();
                if (directory || (entry.path().extension() == ".json" && !name.ends_with(".editor.json")))
                    entries_.push_back({entry.path(), (directory ? "[dir] " : "") + name, directory});
            }
            std::sort(entries_.begin(), entries_.end(), [](const Entry& a, const Entry& b) { return a.path < b.path; });
        } catch (const std::exception& e) { entries_.clear(); error_ = e.what(); }
    }
    bool loaded() const { return loaded_; }
    const auto& entries() const { return entries_; }
    const auto& path() const { return path_; }
    const auto& error() const { return error_; }
  private:
    bool loaded_ = false;
    std::filesystem::path path_ = ".";
    std::vector<Entry> entries_;
    std::string error_;
};
} // namespace battery::ui
