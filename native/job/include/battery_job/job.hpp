#pragma once

#include "battery_native/run_configuration.hpp"
#include <cstdint>
#include <filesystem>
#include <functional>
#include <nlohmann/json.hpp>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

namespace battery::job {
// This protocol belongs to the process adapter, never to the numerical solver.
inline constexpr int schema_version = 1;

struct LifecycleConfig {
    std::uint64_t max_cycles = 0;
    double charge_current_a = 0.; // 0 = infer from scenario or 1C
    double discharge_current_a = 0.;
    double station_power_kw = 0.;      // 0 = unlimited charger power
    double charge_window_min = 0.;     // 0 = derive from dod_fraction / cycle_duration_s
    double discharge_rest_min = 0.;    // 0 = derive from dod_fraction / cycle_duration_s
    double initial_aging_pct = 0.;     // 0..35% pre-aged initial state
    double cycle_duration_s = 3600.;
    double dod_fraction = 0.;          // 0 = use cycle_duration_s/2; (0,1] = target DoD per cycle
    double ambient_temperature_k = 0.; // 0 = infer from scenario
    double heat_transfer_w_per_k = 0.; // >0 forces 0D mode; 0 = use enclosure cooling if present
    bool use_enclosure_cooling = true;
    std::string bms_preset = "off";         // "off" | "flat_60c" | "moderate_42c" | "conservative_35c" | "custom"
    std::string bms_sensor_mode = "hotspot"; // "hotspot" | "pack_mean" | "inlet_cell" | "outlet_cell"
    bool cold_ramp_enabled = false;
    double bms_cutoff_c = 60.;
    double bms_resume_c = 52.;
    std::vector<std::pair<double, double>> derating_curve; // optional custom [{temp_c, current_fraction}]
    bool busbar_fault_enabled = false; // deterministic single-cell tab/busbar contact fault
    int busbar_fault_cell = -1;        // -1 = middle cell
    bool open_contactor_on_3d = true;  // BMS opens external charger contactor upon 3D escalation
    bool stop_on_runaway = true;
    bool stop_on_runaway_set = false;
    double runaway_window_s = 600.;
    double max_runaway_window_s = 2400.;
    double relaxation_hold_s = 30.;
    // Batch manufacturing-spread ensemble (1 = single pack; >1 = N packs with per-cell tolerances)
    std::uint64_t ensemble_runs = 1;
    double capacity_spread_pct = 0.;
    double dcir_spread_pct = 0.;
    double cooling_spread_pct = 0.;
    double busbar_fault_prob = 0.;
    double busbar_fault_mohm = 2.0;
    std::uint64_t seed = 0;
};

struct Request {
    std::string job_id, attempt_id;
    std::string mode = "full_3d";
    std::filesystem::path scenario_path, restart_from;
    RunConfiguration run;
    double observation_interval_s = 1.;
    bool recording_enabled = false;
    double recording_interval_s = 0.; // 0 = inherit observation_interval_s
    double progress_interval_wall_s = 1.;
    double checkpoint_interval_wall_s = 0.; // zero: final/cancel/limit only
    bool save_final_checkpoint = false;
    double wall_time_limit_s = 0.;
    std::uint64_t step_limit = 0; // additional accepted substeps in this attempt
    // Preflight resource limits checked BEFORE CUDA allocation (0 = unlimited).
    std::uint64_t max_cells = 0;
    double max_duration_s = 0.;
    std::uint64_t max_grid_voxels = 0;
    LifecycleConfig lifecycle;
};

Request parse_request(const nlohmann::json&, const std::filesystem::path& base);
nlohmann::json effective_request(const Request&);
std::string build_id();
std::string physics_contract(const Request&, const nlohmann::json& scenario);

// Preflight validation only: validates request envelope, path confinement,
// scenario loading, and resource limits WITHOUT allocating CUDA memory.
// Exit: 0 valid, 2 invalid_request, 1 I/O or internal error.
int validate_only(const std::filesystem::path& request_path, std::ostream& events);

// Prints the bundled battery preset catalog with build_id to stdout.
int dump_catalog(std::ostream& out);

// Compiles a declarative `tungar-pack-v1` JSON into a validated `battery-sim.experiment`
// document using the bundled calibrated cell presets and enclosure/heater builders.
int build_pack(const std::filesystem::path& pack_path, std::ostream& out);

// output_directory must not exist. stdout is NDJSON; diagnostics go to stderr
// in the executable. Stop is checked BETWEEN outer intervals, never mid-step.
// Exit: 0 completed (even if expectations differ), 1 failed, 2 invalid_request,
// 3 output_exists, 124 limit_reached, 130 cancelled.
int execute(const std::filesystem::path& request_path, const std::filesystem::path& output_directory,
            std::ostream& events, const std::function<bool()>& stop = {});
} // namespace battery::job
