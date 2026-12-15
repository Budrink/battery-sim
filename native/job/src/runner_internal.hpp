#pragma once

// Layer 5 (Worker Job Adapter — Internal Module Interface):
// Shared helper declarations across preflight, catalog export, scene/trajectory
// serialization, lifecycle cycling phase, and the main execute() orchestrator.

#include "battery_job/job.hpp"
#include "battery_native/simulation/simulation.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

namespace battery::job::detail {

struct PreflightMetrics {
    std::uint64_t battery_cells = 0;
    std::uint64_t total_objects = 0;
    std::uint64_t grid_voxels = 0;
    double duration_s = 0.;
};

struct LifecycleResult {
    bool triggered = false;
    std::uint64_t cycles_completed = 0;
    std::uint64_t triggered_at_cycle = 0;
    std::size_t trigger_cell_index = 0;
    std::string trigger_cell_id;
    std::string trigger_reason;
    double peak_cycle_temperature_k = 0.;
};

// Preflight accounting & limit enforcement (preflight.cpp)
PreflightMetrics compute_preflight(const Scenario& scenario);
void enforce_preflight_limits(const Request& request, const Scenario& scenario, const PreflightMetrics& m);

// Scene / trajectory serialization & restart I/O (scene_serializer.cpp)
nlohmann::json build_scene_json(const Scenario& scenario);
nlohmann::json cell_snapshot(const Simulation& sim);
nlohmann::json recording_frame(const Simulation& sim);
nlohmann::json expectations(const Simulation& sim);
void save_restart(const std::filesystem::path& dir, const Request& request, const Simulation& sim,
                  const std::string& contract, std::size_t number);
std::string read_restart(const Request& request, const std::string& contract);

class TrajectoryWriter {
  public:
    explicit TrajectoryWriter(const std::filesystem::path& output_dir);
    void append(const Simulation& sim);
    void finish();

  private:
    std::filesystem::path index_path_;
    std::ofstream stream_;
    std::vector<double> times_;
    std::vector<std::uint64_t> offsets_;
};

// Accelerated cycling / lifecycle aging phase (lifecycle_phase.cpp)
LifecycleResult run_lifecycle_phase(Scenario& scenario, const LifecycleConfig& lc,
                                    const std::filesystem::path& output_dir,
                                    const std::function<bool()>& stop);

} // namespace battery::job::detail
