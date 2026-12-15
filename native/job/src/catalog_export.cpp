// Layer 5 (Worker Job Adapter): Hydrated battery catalog export (--dump-catalog).

#include "battery_job/job.hpp"
#include "artifacts.hpp"

#include <cstdlib>
#include <filesystem>
#include <vector>

namespace battery::job {

int dump_catalog(std::ostream& out) {
    using nlohmann::json;
    try {
        std::vector<std::filesystem::path> candidates;
        if (const char* env_dir = std::getenv("TUNGAR_CATALOG_DIR"); env_dir && *env_dir)
            candidates.emplace_back(std::filesystem::path(env_dir) / "catalog.json");
        candidates.emplace_back("/usr/local/share/tungar/catalog/catalog.json");
        candidates.emplace_back("examples/contracts/batteries/catalog.json");
        for (const auto& p : candidates) {
            if (std::filesystem::is_regular_file(p)) {
                auto catalog = read_json(p, 4 * 1024 * 1024);
                const auto cat_dir = p.parent_path();
                if (catalog.contains("models") && catalog["models"].is_array()) {
                    for (auto& entry : catalog["models"]) {
                        if (!entry.is_object() || !entry.contains("path") || !entry["path"].is_string())
                            continue;
                        const auto fname = std::filesystem::path(entry["path"].get<std::string>()).filename();
                        const auto mp = cat_dir / fname;
                        if (std::filesystem::is_regular_file(mp)) {
                            entry["model"] = read_json(mp, 4 * 1024 * 1024);
                        }
                    }
                }
                catalog["build_id"] = build_id();
                catalog["schema_version"] = schema_version;
                out << catalog.dump(2) << '\n' << std::flush;
                return 0;
            }
        }
        out << json({{"schema_version", schema_version},
                     {"status", "failed"},
                     {"error", "Battery catalog not found"},
                     {"build_id", build_id()},
                     {"exit_code", 1}})
                   .dump()
            << '\n'
            << std::flush;
        return 1;
    } catch (const std::exception& e) {
        out << json({{"schema_version", schema_version},
                     {"status", "failed"},
                     {"error", e.what()},
                     {"build_id", build_id()},
                     {"exit_code", 1}})
                   .dump()
            << '\n'
            << std::flush;
        return 1;
    }
}

} // namespace battery::job
