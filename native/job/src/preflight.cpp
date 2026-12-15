// Layer 5 (Worker Job Adapter): Scenario preflight metrics, limit guards,
// and dry-run request validation (--validate).

#include "runner_internal.hpp"
#include "artifacts.hpp"
#include "battery_native/geometry/control_volume_geometry.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace battery::job {
namespace detail {

PreflightMetrics compute_preflight(const Scenario& scenario) {
    PreflightMetrics m;
    m.total_objects = scenario.cells.size();
    m.duration_s = scenario.settings.duration_s;
    std::uint64_t voxels = scenario.gas_compartments.size();
    for (const auto& c : scenario.cells) {
        if (c.is_battery)
            ++m.battery_cells;
        if (c.control_volumes) {
            voxels += c.control_volumes->volumes.size();
        } else {
            const auto d0 = static_cast<std::uint64_t>(std::max(1, c.thermal_divisions[0]));
            const auto d1 = static_cast<std::uint64_t>(std::max(1, c.thermal_divisions[1]));
            const auto d2 = static_cast<std::uint64_t>(std::max(1, c.thermal_divisions[2]));
            voxels += d0 * d1 * d2;
        }
    }
    m.grid_voxels = voxels;
    return m;
}

void enforce_preflight_limits(const Request& request, const Scenario& scenario, const PreflightMetrics& m) {
    if (!std::isfinite(scenario.settings.duration_s) || scenario.settings.duration_s <= 0. ||
        !std::isfinite(scenario.settings.max_dt_s) || scenario.settings.max_dt_s <= 0. ||
        !std::isfinite(scenario.settings.output_interval_s) || scenario.settings.output_interval_s <= 0.)
        throw std::invalid_argument("Invalid scenario time settings");
    if (request.max_cells > 0 && m.battery_cells > request.max_cells)
        throw std::invalid_argument("Scenario battery count exceeds limits.max_cells");
    const double effective_duration = request.mode == "lifecycle_only"
                                          ? 0.
                                          : (request.mode == "mixed_lifecycle_to_3d"
                                                 ? request.lifecycle.max_runaway_window_s
                                                 : scenario.settings.duration_s);
    if (request.max_duration_s > 0. && effective_duration > request.max_duration_s)
        throw std::invalid_argument("Scenario duration exceeds limits.max_duration_s");
    if (request.max_grid_voxels > 0 && m.grid_voxels > request.max_grid_voxels)
        throw std::invalid_argument("Scenario voxel count exceeds limits.max_grid_voxels");
}

} // namespace detail

int validate_only(const std::filesystem::path& request_path, std::ostream& events) {
    using nlohmann::json;
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    auto elapsed = [&] { return std::chrono::duration<double>(Clock::now() - started).count(); };
    json identity = {{"schema_version", schema_version}, {"job_id", nullptr}, {"attempt_id", nullptr}};
    std::string stage = "validation";
    try {
        const auto input = read_json(request_path, 1024 * 1024);
        const auto request = parse_request(input, std::filesystem::absolute(request_path).parent_path());
        identity["job_id"] = request.job_id;
        identity["attempt_id"] = request.attempt_id;
        const auto scenario_json = read_json(request.scenario_path);
        if (!scenario_json.is_object())
            throw std::invalid_argument("Scenario must be an object");
        auto scenario = load_run(request.scenario_path.string(), request.run);
        const auto metrics = detail::compute_preflight(scenario);
        detail::enforce_preflight_limits(request, scenario, metrics);
        json out = identity;
        out.update({{"type", "terminal"},
                    {"sequence", 0},
                    {"wall_s", elapsed()},
                    {"status", "valid"},
                    {"mode", request.mode},
                    {"build_id", build_id()},
                    {"exit_code", 0},
                    {"preflight",
                     {{"battery_cells", metrics.battery_cells},
                      {"total_objects", metrics.total_objects},
                      {"grid_voxels", metrics.grid_voxels},
                      {"duration_s", metrics.duration_s}}}});
        events << out.dump() << '\n' << std::flush;
        return 0;
    } catch (const std::exception& e) {
        const bool io_failure = dynamic_cast<const std::ios_base::failure*>(&e) ||
                                dynamic_cast<const std::filesystem::filesystem_error*>(&e);
        const int code = io_failure ? 1 : 2;
        json out = identity;
        out.update({{"type", "terminal"},
                    {"sequence", 0},
                    {"wall_s", elapsed()},
                    {"status", io_failure ? "failed" : "invalid_request"},
                    {"stage", stage},
                    {"error", e.what()},
                    {"exit_code", code},
                    {"build_id", build_id()}});
        events << out.dump() << '\n' << std::flush;
        return code;
    }
}

} // namespace battery::job
