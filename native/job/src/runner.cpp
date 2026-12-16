// Layer 5 (Worker Job Adapter): Main job execution orchestrator.
// Delegates preflight, catalog export, serialization, and lifecycle cycling to
// preflight.cpp, catalog_export.cpp, scene_serializer.cpp, and lifecycle_phase.cpp.

#include "runner_internal.hpp"
#include "artifacts.hpp"

#include <chrono>
#include <cmath>
#include <fstream>
#include <memory>
#include <stdexcept>

namespace battery::job {

int execute(const std::filesystem::path& request_path, const std::filesystem::path& output_directory,
            std::ostream& events, const std::function<bool()>& stop) {
    using nlohmann::json;
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    auto elapsed = [&] { return std::chrono::duration<double>(Clock::now() - started).count(); };
    json identity = {{"schema_version", schema_version}, {"job_id", nullptr}, {"attempt_id", nullptr}};
    std::uint64_t sequence = 0;
    auto emit = [&](json message) {
        message.update(identity);
        message["sequence"] = sequence++;
        message["wall_s"] = elapsed();
        events << message.dump() << '\n' << std::flush;
        if (!events)
            throw std::runtime_error("Cannot write worker event stream");
    };
    bool owns_output = false;
    json last_confirmed_time = nullptr;
    std::string stage = "output";
    try {
        // Never reuse a directory, even for the same job/attempt. The queue owns
        // deduplication; the worker cannot silently overwrite a previous result.
        if (!std::filesystem::exists(output_directory) && !std::filesystem::is_symlink(output_directory))
            owns_output = std::filesystem::create_directory(output_directory);
        if (!owns_output) {
            emit({{"type", "terminal"},
                  {"status", "rejected"},
                  {"reason", "output_exists"},
                  {"exit_code", 3}});
            return 3;
        }
        stage = "validation";
        const auto input = read_json(request_path, 1024 * 1024);
        const auto request = parse_request(input, std::filesystem::absolute(request_path).parent_path());
        identity["job_id"] = request.job_id;
        identity["attempt_id"] = request.attempt_id;
        const auto scenario_json = read_json(request.scenario_path);
        if (!scenario_json.is_object())
            throw std::invalid_argument("Scenario must be an object");
        const auto contract = physics_contract(request, scenario_json);
        atomic_json(output_directory / "request.json", input);
        atomic_json(output_directory / "effective-request.json", effective_request(request));
        atomic_json(output_directory / "scenario.json", scenario_json);
        auto scenario = load_run((output_directory / "scenario.json").string(), request.run);
        const auto preflight = detail::compute_preflight(scenario);
        detail::enforce_preflight_limits(request, scenario, preflight);
        atomic_json(output_directory / "scene.json", detail::build_scene_json(scenario));
        atomic_json(output_directory / "provenance.json",
                    {{"schema_version", schema_version},
                     {"build_id", build_id()},
                     {"mode", request.mode},
                     {"scenario_checksum_fnv1a64", checksum(scenario_json.dump())},
                     {"physics_contract", json::parse(contract)},
                     {"checkpoint_portability", "compatible build only; not a public interchange format"}});

        detail::LifecycleResult lifecycle_res;
        if (request.mode == "mixed_lifecycle_to_3d" || request.mode == "lifecycle_only") {
            stage = "lifecycle";
            emit({{"type", "started"},
                  {"status", "running"},
                  {"mode", request.mode},
                  {"build_id", build_id()},
                  {"started_at_s", 0.}});
            lifecycle_res =
                detail::run_lifecycle_phase(scenario, scenario_json, request.mode, request.lifecycle, output_directory, stop);
            if (request.mode == "lifecycle_only" || !lifecycle_res.triggered) {
                const bool was_cancelled = stop && stop();
                const std::string status = was_cancelled ? "cancelled" : "completed";
                const std::string reason = was_cancelled ? "cancel_requested" : "cycles_completed";
                const int exit_code = was_cancelled ? 130 : 0;
                const std::string outcome = was_cancelled
                                                ? "cancelled"
                                                : (lifecycle_res.isc_hazard_cycle > 0 ? "isc_hazard_reached" : "safe_no_trigger");
                json result = identity;
                result.update({{"status", status},
                               {"reason", reason},
                               {"mode", request.mode},
                               {"exit_code", exit_code},
                               {"build_id", build_id()},
                               {"wall_s", elapsed()},
                               {"runaway_triggered", lifecycle_res.triggered},
                               {"safety_outcome", outcome},
                               {"max_temperature_k", lifecycle_res.peak_cycle_temperature_k},
                               {"lifecycle",
                                {{"cycles_completed", lifecycle_res.cycles_completed},
                                 {"max_cycles", request.lifecycle.max_cycles},
                                 {"peak_cycle_temperature_k", lifecycle_res.peak_cycle_temperature_k},
                                 {"eol80_cycle", lifecycle_res.eol80_cycle},
                                 {"eol80_fec", lifecycle_res.eol80_fec},
                                 {"total_fec", lifecycle_res.total_fec},
                                 {"isc_hazard_cycle", lifecycle_res.isc_hazard_cycle},
                                 {"isc_mechanism", lifecycle_res.isc_mechanism},
                                 {"final_soh", lifecycle_res.final_soh},
                                 {"final_loss_sei_pct", lifecycle_res.final_loss_sei_pct},
                                 {"final_loss_plating_pct", lifecycle_res.final_loss_plating_pct},
                                 {"final_loss_electrolyte_pct", lifecycle_res.final_loss_electrolyte_pct},
                                 {"final_loss_lam_pct", lifecycle_res.final_loss_lam_pct},
                                 {"final_busbar_ox_mohm", lifecycle_res.final_busbar_ox_mohm},
                                 {"fluid_is_liquid", lifecycle_res.fluid_is_liquid},
                                 {"final_fluid_health_pct", lifecycle_res.final_fluid_health_pct},
                                 {"final_fluid_bdv_kv", lifecycle_res.final_fluid_bdv_kv}}},
                               {"artifacts",
                                {{"scene", "scene.json"},
                                 {"cycles", "cycles.ndjson"},
                                 {"provenance", "provenance.json"}}}});
                if (lifecycle_res.has_ensemble) {
                    result["lifecycle"]["ensemble"] = lifecycle_res.ensemble_summary;
                    result["artifacts"]["ensemble"] = "ensemble.json";
                    if (lifecycle_res.ensemble_summary.value("runaway_count", 0) > 0)
                        result["safety_outcome"] = "ensemble_runaway_detected";
                }
                atomic_json(output_directory / "result.json", result);
                try {
                    emit({{"type", "terminal"},
                          {"status", status},
                          {"reason", reason},
                          {"result", "result.json"},
                          {"exit_code", exit_code}});
                } catch (...) {
                }
                return exit_code;
            }
            // Escalate to 3D CUDA solver with extended cap so rising T is never falsely declared safe.
            scenario.settings.duration_s = request.lifecycle.max_runaway_window_s;
            emit({{"type", "lifecycle_escalated"},
                  {"status", "running"},
                  {"cycle", lifecycle_res.triggered_at_cycle},
                  {"trigger_cell", lifecycle_res.trigger_cell_id},
                  {"trigger_reason", lifecycle_res.trigger_reason}});
        }

        stage = "restart";
        const auto restart_bytes =
            request.restart_from.empty() ? std::string{} : detail::read_restart(request, contract);
        stage = "initialization";
        Simulation sim(std::move(scenario));
        stage = "restart";
        if (!request.restart_from.empty())
            sim.restore_checkpoint(restart_bytes, contract);
        stage = "execution";
        last_confirmed_time = sim.time_s();
        const double started_at_s = sim.time_s();
        const auto first_step = sim.step_count();
        std::size_t event_cursor = request.restart_from.empty() ? 0 : sim.events().size();
        std::size_t checkpoint_number = 0;
        double last_observation = -1., last_recording = -1., last_progress = -request.progress_interval_wall_s;
        double last_checkpoint_wall = elapsed();
        std::ofstream observations, physical_events;
        observations.exceptions(std::ios::failbit | std::ios::badbit);
        physical_events.exceptions(std::ios::failbit | std::ios::badbit);
        observations.open(output_directory / "observations.ndjson");
        physical_events.open(output_directory / "events.ndjson");
        std::unique_ptr<detail::TrajectoryWriter> recorder;
        if (request.recording_enabled)
            recorder = std::make_unique<detail::TrajectoryWriter>(output_directory);

        auto observe = [&](bool force) {
            if (sim.time_s() == last_observation)
                return;
            if (force || sim.time_s() >= last_observation + request.observation_interval_s) {
                observations << detail::cell_snapshot(sim).dump() << '\n';
                last_observation = sim.time_s();
            }
        };
        auto record = [&](bool force) {
            if (!recorder || sim.time_s() == last_recording)
                return;
            if (force || sim.time_s() >= last_recording + request.recording_interval_s) {
                recorder->append(sim);
                last_recording = sim.time_s();
            }
        };
        auto progress = [&](bool force) {
            if (force || elapsed() - last_progress >= request.progress_interval_wall_s) {
                observations.flush();
                emit({{"type", "progress"},
                      {"status", "running"},
                      {"time_s", sim.time_s()},
                      {"target_time_s", sim.scenario().settings.duration_s},
                      {"steps", sim.step_count()},
                      {"max_temperature_k", sim.max_temperature_k()}});
                last_progress = elapsed();
            }
        };
        if (request.mode == "full_3d") {
            emit({{"type", "started"},
                  {"status", "running"},
                  {"mode", request.mode},
                  {"build_id", build_id()},
                  {"device", sim.device_name()},
                  {"started_at_s", started_at_s}});
        }
        observe(true);
        record(true);
        progress(true);

        std::string status = "completed", reason = "duration_reached";
        int exit_code = 0;
        double prev_max_t = sim.max_temperature_k();
        double cooling_since_s = -1.;
        bool equilibrium_returned = false;

        while (!sim.finished()) {
            if (stop && stop()) {
                status = "cancelled";
                reason = "cancel_requested";
                exit_code = 130;
                break;
            }
            if ((request.wall_time_limit_s > 0. && elapsed() >= request.wall_time_limit_s) ||
                (request.step_limit > 0 && sim.step_count() - first_step >= request.step_limit)) {
                status = "limit_reached";
                reason = "resource_limit";
                exit_code = 124;
                break;
            }
            sim.advance();
            last_confirmed_time = sim.time_s();

            const double cur_max_t = sim.max_temperature_k();
            bool any_active_runaway = false;
            for (const auto& c : sim.cells()) {
                if (c.mode == CellMode::Runaway) {
                    any_active_runaway = true;
                    break;
                }
            }
            if (cur_max_t > prev_max_t + 1e-4 || any_active_runaway) {
                cooling_since_s = -1.;
            } else if (cooling_since_s < 0.) {
                cooling_since_s = sim.time_s();
            }
            prev_max_t = cur_max_t;

            while (event_cursor < sim.events().size()) {
                const auto& e = sim.events()[event_cursor++];
                json event = {{"schema_version", schema_version},
                              {"type", "physical_event"},
                              {"time_s", e.time_s},
                              {"kind", e.kind},
                              {"entity_id", e.entity_id}};
                physical_events << event.dump() << '\n' << std::flush;
                emit(event);
            }
            observe(false);
            record(false);
            progress(false);
            if (request.checkpoint_interval_wall_s > 0. &&
                elapsed() - last_checkpoint_wall >= request.checkpoint_interval_wall_s) {
                detail::save_restart(output_directory, request, sim, contract, checkpoint_number++);
                last_checkpoint_wall = elapsed();
                emit({{"type", "checkpoint"}, {"time_s", sim.time_s()}, {"manifest", "checkpoint.json"}});
            }
            if (request.mode == "mixed_lifecycle_to_3d" && sim.time_s() >= request.lifecycle.runaway_window_s) {
                if (cooling_since_s >= 0. &&
                    (sim.time_s() - cooling_since_s) >= request.lifecycle.relaxation_hold_s) {
                    equilibrium_returned = true;
                    reason = sim.runaway_order().empty() ? "relaxed_to_equilibrium" : "runaway_relaxed";
                    break;
                }
            }
        }
        observe(true);
        record(true);
        observations.flush();
        if (recorder)
            recorder->finish();

        const double residual = sim.energy_balance_residual_j();
        const double chemical_residual = sim.chemical_balance_residual_j();
        if (!std::isfinite(residual) || !std::isfinite(chemical_residual))
            throw std::runtime_error("Nonfinite final balance");
        bool wrote_checkpoint = checkpoint_number > 0;
        if (request.save_final_checkpoint) {
            detail::save_restart(output_directory, request, sim, contract, checkpoint_number++);
            wrote_checkpoint = true;
        }
        observations.close();
        physical_events.close();

        json order = json::array();
        for (auto i : sim.runaway_order())
            order.push_back(sim.scenario().cells[i].id);

        json artifacts = {{"scene", "scene.json"},
                          {"observations", "observations.ndjson"},
                          {"events", "events.ndjson"},
                          {"provenance", "provenance.json"}};
        if (wrote_checkpoint)
            artifacts["checkpoint"] = "checkpoint.json";
        if (request.recording_enabled) {
            artifacts["trajectory"] = "trajectory.cbor.z";
            artifacts["trajectory_index"] = "trajectory.index.json";
        }
        if (request.mode == "mixed_lifecycle_to_3d")
            artifacts["cycles"] = "cycles.ndjson";

        json result = identity;
        result.update({{"status", status},
                       {"reason", reason},
                       {"mode", request.mode},
                       {"exit_code", exit_code},
                       {"build_id", build_id()},
                       {"started_at_s", started_at_s},
                       {"time_s", sim.time_s()},
                       {"target_time_s", sim.scenario().settings.duration_s},
                       {"steps", sim.step_count()},
                       {"attempt_steps", sim.step_count() - first_step},
                       {"wall_s", elapsed()},
                       {"runaway_order", order},
                       {"max_temperature_k", sim.max_temperature_k()},
                       {"thermal_equilibrium_returned",
                        cooling_since_s >= 0. && (request.mode != "mixed_lifecycle_to_3d" || equilibrium_returned)},
                       {"validation",
                        {{"scenario_expectations", detail::expectations(sim)},
                         {"energy_balance_residual_j", residual},
                         {"chemical_balance_residual_j", chemical_residual}}},
                       {"artifacts", artifacts}});
        if (request.mode == "mixed_lifecycle_to_3d") {
            const bool had_runaway = !sim.runaway_order().empty();
            const std::string outcome =
                had_runaway ? "thermal_runaway" : (equilibrium_returned ? "relaxed_to_equilibrium" : "unresolved_rising");
            result["runaway_triggered"] = had_runaway;
            result["safety_outcome"] = outcome;
            result["lifecycle"] = {{"cycles_completed", lifecycle_res.cycles_completed},
                                   {"triggered_at_cycle", lifecycle_res.triggered_at_cycle},
                                   {"trigger_cell", lifecycle_res.trigger_cell_id},
                                   {"trigger_reason", lifecycle_res.trigger_reason},
                                   {"peak_cycle_temperature_k", lifecycle_res.peak_cycle_temperature_k}};
            if (lifecycle_res.has_ensemble) {
                result["lifecycle"]["ensemble"] = lifecycle_res.ensemble_summary;
                result["artifacts"]["ensemble"] = "ensemble.json";
            }
        }
        atomic_json(output_directory / "result.json", result);
        try {
            emit({{"type", "terminal"},
                  {"status", status},
                  {"reason", reason},
                  {"time_s", sim.time_s()},
                  {"result", "result.json"},
                  {"exit_code", exit_code}});
        } catch (...) {
        }
        return exit_code;
    } catch (const std::exception& e) {
        const bool io_failure = dynamic_cast<const std::ios_base::failure*>(&e) ||
                                dynamic_cast<const std::filesystem::filesystem_error*>(&e);
        const bool invalid = !io_failure && (stage == "validation" || stage == "restart");
        const int code = invalid ? 2 : 1;
        json error = identity;
        error.update({{"status", invalid ? "invalid_request" : "failed"},
                      {"stage", stage},
                      {"error", e.what()},
                      {"last_confirmed_time_s", last_confirmed_time},
                      {"exit_code", code},
                      {"build_id", build_id()}});
        if (owns_output) {
            try {
                atomic_json(output_directory / "result.json", error);
            } catch (...) {
            }
        }
        try {
            error["type"] = "terminal";
            emit(error);
        } catch (...) {
        }
        return code;
    }
}

} // namespace battery::job
