#pragma once
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <string>
#include <vector>

namespace battery::ui {
// Ready-made battery catalog view model (`examples/contracts/batteries`).
// Loaded once or on explicit Refresh — drawing the Models panel never touches disk.
class BatteryCatalog {
  public:
    struct Entry {
        std::string id;
        std::string label;
        std::string summary;
        std::filesystem::path path;
        nlohmann::json model;
    };

    void ensure_loaded(const std::string& experiment_file_path) {
        if (loaded_)
            return;
        refresh(resolve_default_folder(experiment_file_path));
    }

    void refresh(std::filesystem::path folder) {
        loaded_ = true;
        entries_.clear();
        error_.clear();
        try {
            path_ = std::filesystem::absolute(folder).lexically_normal();
            if (!std::filesystem::exists(path_) || !std::filesystem::is_directory(path_)) {
                error_ = "Battery preset folder not found: " + path_.string();
                return;
            }
            const auto catalog_file = path_ / "catalog.json";
            if (std::filesystem::exists(catalog_file)) {
                nlohmann::json cat;
                std::ifstream(catalog_file) >> cat;
                if (cat.is_object() && cat.value("format", "") == "battery-sim.battery-catalog" &&
                    cat.contains("models") && cat["models"].is_array()) {
                    for (const auto& item : cat["models"]) {
                        const auto filename = item.at("id").get<std::string>() + ".json";
                        const auto candidate = path_ / filename;
                        if (!std::filesystem::exists(candidate))
                            continue;
                        nlohmann::json m;
                        std::ifstream(candidate) >> m;
                        if (m.value("format", "") != "battery-sim.battery")
                            continue;
                        entries_.push_back({m.at("id").get<std::string>(),
                                            item.value("label", m.at("id").get<std::string>()),
                                            item.value("qualification_summary",
                                                       m.at("provenance").value("notes", std::string{})),
                                            candidate,
                                            std::move(m)});
                    }
                    return;
                }
            }
            for (const auto& dir_entry : std::filesystem::directory_iterator(path_)) {
                if (dir_entry.is_directory() || dir_entry.path().extension() != ".json" ||
                    dir_entry.path().filename() == "catalog.json")
                    continue;
                nlohmann::json m;
                std::ifstream(dir_entry.path()) >> m;
                if (!m.is_object() || m.value("format", "") != "battery-sim.battery")
                    continue;
                const auto id = m.at("id").get<std::string>();
                entries_.push_back({id,
                                    id + " (" + m.at("geometry").at("kind").get<std::string>() + ")",
                                    m.at("provenance").value("notes", std::string{}),
                                    dir_entry.path(),
                                    std::move(m)});
            }
            std::sort(entries_.begin(), entries_.end(),
                      [](const Entry& a, const Entry& b) { return a.label < b.label; });
        } catch (const std::exception& e) {
            entries_.clear();
            error_ = e.what();
        }
    }

    bool loaded() const { return loaded_; }
    const std::vector<Entry>& entries() const { return entries_; }
    const std::filesystem::path& path() const { return path_; }
    const std::string& error() const { return error_; }

    static std::filesystem::path resolve_default_folder(const std::string& experiment_file_path) {
        namespace fs = std::filesystem;
        std::vector<fs::path> candidates;
        if (!experiment_file_path.empty()) {
            const auto base = fs::absolute(experiment_file_path).parent_path();
            candidates.push_back(base / "batteries");
            candidates.push_back(base.parent_path() / "batteries");
            candidates.push_back(base.parent_path() / "contracts" / "batteries");
        }
        candidates.push_back(fs::path("examples/contracts/batteries"));
        candidates.push_back(fs::path("../examples/contracts/batteries"));
        candidates.push_back(fs::path("../../examples/contracts/batteries"));
        for (const auto& c : candidates) {
            std::error_code ec;
            if (fs::exists(c, ec) && fs::is_directory(c, ec))
                return fs::weakly_canonical(c, ec);
        }
        return fs::path("examples/contracts/batteries");
    }

  private:
    bool loaded_ = false;
    std::filesystem::path path_ = "examples/contracts/batteries";
    std::vector<Entry> entries_;
    std::string error_;
};
} // namespace battery::ui
