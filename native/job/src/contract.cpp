#include "battery_job/job.hpp"
#include "battery_job_build.hpp"
#include <algorithm>
#include <cmath>
#include <regex>
#include <stdexcept>

namespace battery::job {
namespace {
using nlohmann::json;
void fields(const json& value, std::initializer_list<const char*> allowed) {
    if (!value.is_object())
        throw std::invalid_argument("Expected a JSON object");
    for (const auto& [key, ignored] : value.items()) {
        bool known = false;
        for (const auto* candidate : allowed)
            known |= key == candidate;
        if (!known)
            throw std::invalid_argument("Unknown job field: " + key);
    }
}
double number(const json& value, const char* key, double fallback, bool allow_zero) {
    if (!value.contains(key))
        return fallback;
    if (!value.at(key).is_number())
        throw std::invalid_argument(std::string("Invalid ") + key);
    const double result = value.at(key).get<double>();
    if (!std::isfinite(result) || result < 0. || (!allow_zero && result == 0.))
        throw std::invalid_argument(std::string("Invalid ") + key);
    return result;
}
std::uint64_t uinteger(const json& value, const char* key, std::uint64_t fallback) {
    if (!value.contains(key))
        return fallback;
    if (!value.at(key).is_number_integer() || value.at(key).get<std::int64_t>() < 0)
        throw std::invalid_argument(std::string(key) + " must be a nonnegative integer");
    return value.at(key).get<std::uint64_t>();
}
bool boolean(const json& value, const char* key, bool fallback) {
    if (!value.contains(key))
        return fallback;
    if (!value.at(key).is_boolean())
        throw std::invalid_argument(std::string(key) + " must be a boolean");
    return value.at(key).get<bool>();
}
std::filesystem::path confined_path(const json& value, const char* key, const std::filesystem::path& base) {
    const auto text = value.at(key).get<std::string>();
    if (text.empty() || text.find('\0') != std::string::npos)
        throw std::invalid_argument(std::string("Invalid path: ") + key);
    const std::filesystem::path rel(text);
    if (rel.is_absolute())
        throw std::invalid_argument(std::string("Absolute paths are forbidden: ") + key);
    for (const auto& part : rel) {
        if (part == "..")
            throw std::invalid_argument(std::string("Path traversal is forbidden: ") + key);
    }
    const auto base_abs = std::filesystem::weakly_canonical(std::filesystem::absolute(base));
    const auto resolved = std::filesystem::weakly_canonical(base_abs / rel);
    auto b_it = base_abs.begin();
    auto r_it = resolved.begin();
    for (; b_it != base_abs.end(); ++b_it, ++r_it) {
        if (r_it == resolved.end() || *b_it != *r_it)
            throw std::invalid_argument(std::string("Path escapes job directory: ") + key);
    }
    return resolved;
}
} // namespace

Request parse_request(const json& value, const std::filesystem::path& base) {
    fields(value,
           {"schema_version", "job_id", "attempt_id", "mode", "scenario_path", "run_configuration",
            "observations", "recording", "progress_interval_wall_s", "checkpoint_interval_wall_s",
            "save_final_checkpoint", "limits", "restart_from", "lifecycle"});
    if (!value.at("schema_version").is_number_integer() || value.at("schema_version") != schema_version)
        throw std::invalid_argument("Unsupported job schema_version");
    Request r;
    r.job_id = value.at("job_id").get<std::string>();
    r.attempt_id = value.at("attempt_id").get<std::string>();
    const std::regex id("[A-Za-z0-9][A-Za-z0-9_.-]{0,127}");
    if (!std::regex_match(r.job_id, id) || !std::regex_match(r.attempt_id, id))
        throw std::invalid_argument("Invalid job_id or attempt_id");
    if (value.contains("mode")) {
        if (!value.at("mode").is_string())
            throw std::invalid_argument("mode must be a string");
        r.mode = value.at("mode").get<std::string>();
    }
    if (r.mode != "full_3d" && r.mode != "mixed_lifecycle_to_3d" && r.mode != "lifecycle_only")
        throw std::invalid_argument("Unsupported mode: " + r.mode);

    r.scenario_path = confined_path(value, "scenario_path", base);
    if (value.contains("restart_from")) {
        if (r.mode != "full_3d")
            throw std::invalid_argument("restart_from is only supported in full_3d mode");
        r.restart_from = confined_path(value, "restart_from", base);
    }
    const auto run = value.value("run_configuration", json::object());
    fields(run, {"environment_mesh_scale", "isothermal_batteries"});
    if (run.contains("environment_mesh_scale") &&
        (!run.at("environment_mesh_scale").is_number_integer() || run.at("environment_mesh_scale") < 1 ||
         run.at("environment_mesh_scale") > 8))
        throw std::invalid_argument("environment_mesh_scale must be an integer in 1..8");
    r.run.environment_mesh_scale = run.value("environment_mesh_scale", 1);
    r.run.isothermal_batteries = boolean(run, "isothermal_batteries", false);
    validate_run_configuration(r.run);

    const auto obs = value.value("observations", json::object());
    fields(obs, {"interval_s"});
    r.observation_interval_s = number(obs, "interval_s", 1., false);

    const auto rec = value.value("recording", json::object());
    fields(rec, {"enabled", "interval_s"});
    r.recording_enabled = boolean(rec, "enabled", false);
    r.recording_interval_s = number(rec, "interval_s", r.observation_interval_s, false);

    r.progress_interval_wall_s = number(value, "progress_interval_wall_s", 1., false);
    r.checkpoint_interval_wall_s = number(value, "checkpoint_interval_wall_s", 0., true);
    r.save_final_checkpoint = boolean(value, "save_final_checkpoint", false);

    const auto limits = value.value("limits", json::object());
    fields(limits, {"wall_time_s", "max_steps", "max_cells", "max_duration_s", "max_grid_voxels"});
    r.wall_time_limit_s = number(limits, "wall_time_s", 0., true);
    r.step_limit = uinteger(limits, "max_steps", 0);
    r.max_cells = uinteger(limits, "max_cells", 0);
    r.max_duration_s = number(limits, "max_duration_s", 0., true);
    r.max_grid_voxels = uinteger(limits, "max_grid_voxels", 0);

    if (r.mode == "mixed_lifecycle_to_3d" || r.mode == "lifecycle_only") {
        if (!value.contains("lifecycle") || !value.at("lifecycle").is_object())
            throw std::invalid_argument(r.mode + " requires a lifecycle object");
        const auto& lc = value.at("lifecycle");
        fields(lc, {"max_cycles", "charge_current_a", "discharge_current_a", "station_power_kw",
                    "charge_window_min", "discharge_rest_min", "initial_aging_pct", "cycle_duration_s",
                    "dod_fraction", "ambient_temperature_k", "heat_transfer_w_per_k", "use_enclosure_cooling",
                    "bms_preset", "bms_sensor_mode", "cold_ramp_enabled", "bms_cutoff_c", "bms_resume_c",
                    "derating_curve", "busbar_fault_enabled", "busbar_fault_cell", "open_contactor_on_3d",
                    "stop_on_runaway",
                    "runaway_window_s", "max_runaway_window_s", "relaxation_hold_s", "ensemble_runs",
                    "capacity_spread_pct", "dcir_spread_pct", "cooling_spread_pct", "busbar_fault_prob",
                    "busbar_fault_mohm", "seed"});
        r.lifecycle.max_cycles = uinteger(lc, "max_cycles", 0);
        if (r.lifecycle.max_cycles == 0)
            throw std::invalid_argument("lifecycle.max_cycles must be >= 1");
        r.lifecycle.charge_current_a = number(lc, "charge_current_a", 0., true);
        r.lifecycle.discharge_current_a = number(lc, "discharge_current_a", 0., true);
        r.lifecycle.station_power_kw = number(lc, "station_power_kw", 0., true);
        r.lifecycle.charge_window_min = number(lc, "charge_window_min", 0., true);
        r.lifecycle.discharge_rest_min = number(lc, "discharge_rest_min", 0., true);
        r.lifecycle.initial_aging_pct = number(lc, "initial_aging_pct", 0., true);
        if (r.lifecycle.initial_aging_pct > 50.)
            throw std::invalid_argument("lifecycle.initial_aging_pct must be in [0, 50]");
        r.lifecycle.cycle_duration_s = number(lc, "cycle_duration_s", 3600., false);
        r.lifecycle.dod_fraction = number(lc, "dod_fraction", 0., true);
        if (r.lifecycle.dod_fraction > 1.0)
            throw std::invalid_argument("lifecycle.dod_fraction must be in [0, 1]");
        r.lifecycle.ambient_temperature_k = number(lc, "ambient_temperature_k", 0., true);
        r.lifecycle.heat_transfer_w_per_k = number(lc, "heat_transfer_w_per_k", 0., true);
        r.lifecycle.use_enclosure_cooling = boolean(lc, "use_enclosure_cooling", true);
        if (lc.contains("bms_preset")) {
            if (!lc.at("bms_preset").is_string())
                throw std::invalid_argument("lifecycle.bms_preset must be a string");
            r.lifecycle.bms_preset = lc.at("bms_preset").get<std::string>();
            if (r.lifecycle.bms_preset != "off" && r.lifecycle.bms_preset != "flat_60c" &&
                r.lifecycle.bms_preset != "moderate_42c" && r.lifecycle.bms_preset != "conservative_35c" &&
                r.lifecycle.bms_preset != "custom")
                throw std::invalid_argument("Invalid lifecycle.bms_preset: " + r.lifecycle.bms_preset);
        }
        if (lc.contains("bms_sensor_mode")) {
            if (!lc.at("bms_sensor_mode").is_string())
                throw std::invalid_argument("lifecycle.bms_sensor_mode must be a string");
            r.lifecycle.bms_sensor_mode = lc.at("bms_sensor_mode").get<std::string>();
            if (r.lifecycle.bms_sensor_mode != "hotspot" && r.lifecycle.bms_sensor_mode != "pack_mean" &&
                r.lifecycle.bms_sensor_mode != "inlet_cell" && r.lifecycle.bms_sensor_mode != "outlet_cell")
                throw std::invalid_argument("Invalid lifecycle.bms_sensor_mode: " + r.lifecycle.bms_sensor_mode);
        }
        r.lifecycle.cold_ramp_enabled = boolean(lc, "cold_ramp_enabled", false);
        r.lifecycle.bms_cutoff_c = number(lc, "bms_cutoff_c", 60., false);
        r.lifecycle.bms_resume_c = number(lc, "bms_resume_c", 52., false);
        if (lc.contains("derating_curve") && !lc.at("derating_curve").is_null()) {
            const auto& arr = lc.at("derating_curve");
            if (!arr.is_array() || arr.size() > 64)
                throw std::invalid_argument("lifecycle.derating_curve must be an array of at most 64 points");
            for (const auto& pt : arr) {
                fields(pt, {"temp_c", "current_fraction"});
                if (!pt.contains("temp_c") || !pt.at("temp_c").is_number() ||
                    !pt.contains("current_fraction") || !pt.at("current_fraction").is_number())
                    throw std::invalid_argument("lifecycle.derating_curve point requires numeric temp_c and current_fraction");
                const double t_c = pt.at("temp_c").get<double>();
                const double frac = pt.at("current_fraction").get<double>();
                if (!std::isfinite(t_c) || t_c < -60. || t_c > 150. ||
                    !std::isfinite(frac) || frac < 0. || frac > 1.)
                    throw std::invalid_argument("lifecycle.derating_curve point out of bounds");
                r.lifecycle.derating_curve.emplace_back(t_c, frac);
            }
            std::sort(r.lifecycle.derating_curve.begin(), r.lifecycle.derating_curve.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
        }
        r.lifecycle.busbar_fault_enabled = boolean(lc, "busbar_fault_enabled", false);
        if (lc.contains("busbar_fault_cell") && !lc.at("busbar_fault_cell").is_null()) {
            if (!lc.at("busbar_fault_cell").is_number_integer())
                throw std::invalid_argument("lifecycle.busbar_fault_cell must be an integer");
            r.lifecycle.busbar_fault_cell = lc.at("busbar_fault_cell").get<int>();
        }
        r.lifecycle.open_contactor_on_3d = boolean(lc, "open_contactor_on_3d", true);
        if (lc.contains("stop_on_runaway")) {
            r.lifecycle.stop_on_runaway = boolean(lc, "stop_on_runaway", r.mode != "lifecycle_only");
            r.lifecycle.stop_on_runaway_set = true;
        } else {
            r.lifecycle.stop_on_runaway = (r.mode != "lifecycle_only");
        }
        r.lifecycle.runaway_window_s = number(lc, "runaway_window_s", 600., false);
        r.lifecycle.max_runaway_window_s =
            number(lc, "max_runaway_window_s", std::max(2400., r.lifecycle.runaway_window_s), false);
        if (r.lifecycle.max_runaway_window_s < r.lifecycle.runaway_window_s)
            throw std::invalid_argument("lifecycle.max_runaway_window_s must be >= runaway_window_s");
        r.lifecycle.relaxation_hold_s = number(lc, "relaxation_hold_s", 30., false);
        r.lifecycle.ensemble_runs = uinteger(lc, "ensemble_runs", 1);
        if (r.lifecycle.ensemble_runs < 1 || r.lifecycle.ensemble_runs > 200)
            throw std::invalid_argument("lifecycle.ensemble_runs must be in [1, 200]");
        r.lifecycle.capacity_spread_pct = number(lc, "capacity_spread_pct", 0., true);
        if (r.lifecycle.capacity_spread_pct > 25.)
            throw std::invalid_argument("lifecycle.capacity_spread_pct must be <= 25");
        r.lifecycle.dcir_spread_pct = number(lc, "dcir_spread_pct", 0., true);
        if (r.lifecycle.dcir_spread_pct > 50.)
            throw std::invalid_argument("lifecycle.dcir_spread_pct must be <= 50");
        r.lifecycle.cooling_spread_pct = number(lc, "cooling_spread_pct", 0., true);
        if (r.lifecycle.cooling_spread_pct > 50.)
            throw std::invalid_argument("lifecycle.cooling_spread_pct must be <= 50");
        r.lifecycle.busbar_fault_prob = number(lc, "busbar_fault_prob", 0., true);
        if (r.lifecycle.busbar_fault_prob > 1.0)
            throw std::invalid_argument("lifecycle.busbar_fault_prob must be in [0, 1]");
        r.lifecycle.busbar_fault_mohm = number(lc, "busbar_fault_mohm", 2.0, true);
        r.lifecycle.seed = uinteger(lc, "seed", 0);
    } else if (value.contains("lifecycle")) {
        throw std::invalid_argument("lifecycle is only allowed in lifecycle_only or mixed_lifecycle_to_3d mode");
    }
    return r;
}

json effective_request(const Request& r) {
    json result = {{"schema_version", schema_version},
                   {"job_id", r.job_id},
                   {"attempt_id", r.attempt_id},
                   {"mode", r.mode},
                   {"scenario_path", r.scenario_path.string()},
                   {"run_configuration",
                    {{"environment_mesh_scale", r.run.environment_mesh_scale},
                     {"isothermal_batteries", r.run.isothermal_batteries}}},
                   {"observations", {{"interval_s", r.observation_interval_s}}},
                   {"recording", {{"enabled", r.recording_enabled}, {"interval_s", r.recording_interval_s}}},
                   {"progress_interval_wall_s", r.progress_interval_wall_s},
                   {"checkpoint_interval_wall_s", r.checkpoint_interval_wall_s},
                   {"save_final_checkpoint", r.save_final_checkpoint},
                   {"limits",
                    {{"wall_time_s", r.wall_time_limit_s},
                     {"max_steps", r.step_limit},
                     {"max_cells", r.max_cells},
                     {"max_duration_s", r.max_duration_s},
                     {"max_grid_voxels", r.max_grid_voxels}}}};
    if (!r.restart_from.empty())
        result["restart_from"] = r.restart_from.string();
    if (r.mode == "mixed_lifecycle_to_3d" || r.mode == "lifecycle_only") {
        json lc_out = {{"max_cycles", r.lifecycle.max_cycles},
                       {"charge_current_a", r.lifecycle.charge_current_a},
                       {"discharge_current_a", r.lifecycle.discharge_current_a},
                       {"station_power_kw", r.lifecycle.station_power_kw},
                       {"charge_window_min", r.lifecycle.charge_window_min},
                       {"discharge_rest_min", r.lifecycle.discharge_rest_min},
                       {"initial_aging_pct", r.lifecycle.initial_aging_pct},
                       {"cycle_duration_s", r.lifecycle.cycle_duration_s},
                       {"dod_fraction", r.lifecycle.dod_fraction},
                       {"ambient_temperature_k", r.lifecycle.ambient_temperature_k},
                       {"heat_transfer_w_per_k", r.lifecycle.heat_transfer_w_per_k},
                       {"use_enclosure_cooling", r.lifecycle.use_enclosure_cooling},
                       {"bms_preset", r.lifecycle.bms_preset},
                       {"bms_sensor_mode", r.lifecycle.bms_sensor_mode},
                       {"cold_ramp_enabled", r.lifecycle.cold_ramp_enabled},
                       {"bms_cutoff_c", r.lifecycle.bms_cutoff_c},
                       {"bms_resume_c", r.lifecycle.bms_resume_c},
                       {"busbar_fault_enabled", r.lifecycle.busbar_fault_enabled},
                       {"busbar_fault_cell", r.lifecycle.busbar_fault_cell},
                       {"stop_on_runaway", r.lifecycle.stop_on_runaway},
                       {"runaway_window_s", r.lifecycle.runaway_window_s},
                       {"max_runaway_window_s", r.lifecycle.max_runaway_window_s},
                       {"relaxation_hold_s", r.lifecycle.relaxation_hold_s},
                       {"ensemble_runs", r.lifecycle.ensemble_runs},
                       {"capacity_spread_pct", r.lifecycle.capacity_spread_pct},
                       {"dcir_spread_pct", r.lifecycle.dcir_spread_pct},
                       {"cooling_spread_pct", r.lifecycle.cooling_spread_pct},
                       {"busbar_fault_prob", r.lifecycle.busbar_fault_prob},
                       {"busbar_fault_mohm", r.lifecycle.busbar_fault_mohm},
                       {"seed", r.lifecycle.seed}};
        if (!r.lifecycle.derating_curve.empty()) {
            json curve = json::array();
            for (const auto& [t_c, frac] : r.lifecycle.derating_curve)
                curve.push_back({{"temp_c", t_c}, {"current_fraction", frac}});
            lc_out["derating_curve"] = std::move(curve);
        }
        result["lifecycle"] = std::move(lc_out);
    }
    return result;
}
std::string build_id() {
    return BATTERY_JOB_BUILD_ID;
}
std::string physics_contract(const Request& r, const json& scenario) {
    // Exact canonical content is checked by Simulation::restore_checkpoint.
    // IDs, paths, observations and operational limits do not change physics.
    return json({{"format", "battery-job-physics-v1"},
                 {"build_id", build_id()},
                 {"scenario", scenario},
                 {"run_configuration", effective_request(r).at("run_configuration")}})
        .dump();
}
} // namespace battery::job
