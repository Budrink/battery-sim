#pragma once
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace battery::ui {
// Optional research layers (`examples/battery-models/layer-catalog.json`).
// Chemistry and fixture stay separate from flat battery-sim.battery presets.
class LayerCatalog {
  public:
    struct Entry {
        std::string id;
        std::string label;
        std::string summary;
        std::string model_id;
        std::filesystem::path path;
        nlohmann::json layer;
    };

    void ensure_loaded(const std::string& experiment_file_path) {
        if (loaded_)
            return;
        refresh(resolve_default_path(experiment_file_path));
    }

    void refresh(std::filesystem::path catalog_path) {
        loaded_ = true;
        chemistry_.clear();
        fixtures_.clear();
        error_.clear();
        try {
            path_ = std::filesystem::absolute(catalog_path).lexically_normal();
            if (!std::filesystem::exists(path_)) {
                error_ = "Layer catalog not found: " + path_.string();
                return;
            }
            nlohmann::json cat;
            std::ifstream(path_) >> cat;
            if (!cat.is_object() || cat.value("format", "") != "battery-sim.layer-catalog") {
                error_ = "Expected battery-sim.layer-catalog at " + path_.string();
                return;
            }
            const auto catalog_dir = path_.parent_path();
            auto resolve_layer = [&](const std::string& rel) -> std::filesystem::path {
                const std::filesystem::path as_written(rel);
                const auto filename = as_written.filename();
                std::vector<std::filesystem::path> tries = {
                    as_written,
                    catalog_dir / filename,
                    catalog_dir / as_written,
                };
                for (auto walk = catalog_dir; !walk.empty() && walk != walk.root_path();
                     walk = walk.parent_path()) {
                    tries.push_back(walk / as_written);
                    tries.push_back(walk / filename);
                }
                for (const auto& t : tries) {
                    std::error_code ec;
                    if (std::filesystem::exists(t, ec) && std::filesystem::is_regular_file(t, ec))
                        return std::filesystem::weakly_canonical(t, ec);
                }
                return {};
            };
            auto load_list = [&](const char* key, std::vector<Entry>& out) {
                if (!cat.contains(key) || !cat[key].is_array())
                    return;
                for (const auto& item : cat[key]) {
                    const auto candidate = resolve_layer(item.at("path").get<std::string>());
                    if (candidate.empty())
                        continue;
                    nlohmann::json layer;
                    std::ifstream(candidate) >> layer;
                    out.push_back({item.at("id").get<std::string>(),
                                   item.value("label", item.at("id").get<std::string>()),
                                   item.value("summary", std::string{}),
                                   item.value("model_id", layer.value("model_id", "")),
                                   candidate, std::move(layer)});
                }
            };
            load_list("chemistry", chemistry_);
            load_list("fixtures", fixtures_);
        } catch (const std::exception& e) {
            chemistry_.clear();
            fixtures_.clear();
            error_ = e.what();
        }
    }

    bool loaded() const { return loaded_; }
    const std::vector<Entry>& chemistry() const { return chemistry_; }
    const std::vector<Entry>& fixtures() const { return fixtures_; }
    const std::filesystem::path& path() const { return path_; }
    const std::string& error() const { return error_; }

    static std::filesystem::path resolve_default_path(const std::string& experiment_file_path) {
        namespace fs = std::filesystem;
        std::vector<fs::path> candidates;
        if (!experiment_file_path.empty()) {
            const auto base = fs::absolute(experiment_file_path).parent_path();
            candidates.push_back(base / "battery-models" / "layer-catalog.json");
            candidates.push_back(base.parent_path() / "battery-models" / "layer-catalog.json");
            candidates.push_back(base.parent_path().parent_path() / "battery-models" / "layer-catalog.json");
        }
        candidates.push_back(fs::path("examples/battery-models/layer-catalog.json"));
        candidates.push_back(fs::path("../examples/battery-models/layer-catalog.json"));
        candidates.push_back(fs::path("../../examples/battery-models/layer-catalog.json"));
        for (const auto& c : candidates) {
            std::error_code ec;
            if (fs::exists(c, ec) && fs::is_regular_file(c, ec))
                return fs::weakly_canonical(c, ec);
        }
        return fs::path("examples/battery-models/layer-catalog.json");
    }

  private:
    bool loaded_ = false;
    std::filesystem::path path_ = "examples/battery-models/layer-catalog.json";
    std::vector<Entry> chemistry_;
    std::vector<Entry> fixtures_;
    std::string error_;
};
} // namespace battery::ui
