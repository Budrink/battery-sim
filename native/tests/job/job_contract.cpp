#include "battery_job/job.hpp"
#include "battery_native/simulation/simulation.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <unistd.h>

namespace {
using nlohmann::json;
namespace fs = std::filesystem;
void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
json read(const fs::path& path) {
    std::ifstream in(path);
    json value;
    in >> value;
    return value;
}
void write(const fs::path& path, const json& value) {
    std::ofstream out(path);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << value.dump(2);
}
std::string bytes(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}
json last_sample(const fs::path& path) {
    std::ifstream in(path);
    json result;
    std::string line;
    while (std::getline(in, line))
        result = json::parse(line);
    return result;
}
void compare(const battery::Simulation& sim, const json& sample) {
    require(sim.time_s() == sample.at("time_s"), "Different final time");
    require(sim.cells().size() == sample.at("cells").size(), "Different topology");
    for (std::size_t i = 0; i < sim.cells().size(); ++i) {
        const auto& c = sim.cells()[i];
        const auto& actual = sample.at("cells").at(i);
        require(c.temperature_k == actual.at("temperature_k"), "Different temperature");
        require(sim.cell_temperature_observation().mean_k().at(i) == actual.at("temperature_mean_1s_k"),
                "Output cadence/restart changed one-second temperature observation");
        require(c.damage == actual.at("damage"), "Different damage");
        require(c.stored_energy_j == actual.at("stored_energy_j"), "Different stored energy");
        require(c.chemical_energy_remaining_j == actual.at("chemical_energy_remaining_j"),
                "Different chemical inventory");
        require(std::string(battery::name(c.mode)) == actual.at("mode"), "Different cell mode");
    }
}
} // namespace
int main(int argc, char** argv) {
    try {
        require(argc == 2, "Expected synthetic scenario path");
        char pattern[] = "/tmp/battery-job-test-XXXXXX";
        const char* directory = mkdtemp(pattern);
        require(directory, "Cannot create test directory");
        const fs::path root(directory);
        auto scenario = read(argv[1]);
        scenario["simulation"]["duration_s"] = .03;
        scenario["simulation"]["step_interval_s"] = .01;
        write(root / "scenario.json", scenario);
        json request = {{"schema_version", 1},
                        {"job_id", "test"},
                        {"attempt_id", "base"},
                        {"scenario_path", "scenario.json"},
                        {"observations", {{"interval_s", .005}}}};
        write(root / "job.json", request);
        auto parsed = battery::job::parse_request(request, root);
        require(parsed.run.environment_mesh_scale == 1 && !parsed.run.isothermal_batteries,
                "Defaults change physics");
        for (auto mutation :
             {json{{"schema_version", 2}}, json{{"schema_version", 1.0}}, json{{"unknown", true}},
              json{{"job_id", "../escape"}}, json{{"observations", {{"interval_s", 0}}}},
              json{{"limits", {{"max_steps", -1}}}}, json{{"limits", {{"max_steps", 1.2}}}},
              json{{"run_configuration", {{"environment_mesh_scale", 1.5}}}}}) {
            auto invalid = request;
            invalid.update(mutation);
            bool rejected = false;
            try {
                battery::job::parse_request(invalid, root);
            } catch (const std::exception&) {
                rejected = true;
            }
            require(rejected, "Invalid envelope accepted");
        }
        battery::Simulation baseline(battery::load_run((root / "scenario.json").string()));
        baseline.run_to_end();
        auto run = [&](const std::string& attempt, json value, const std::function<bool()>& stop = {}) {
            value["attempt_id"] = attempt;
            write(root / "job.json", value);
            std::ostringstream events;
            const int code = battery::job::execute(root / "job.json", root / attempt, events, stop);
            std::istringstream input(events.str());
            std::string line;
            std::uint64_t sequence = 0;
            while (std::getline(input, line))
                require(json::parse(line).at("sequence") == sequence++, "Invalid event sequence");
            require(sequence > 0, "No machine-readable status");
            return code;
        };
        require(run("full", request) == 0, "Full worker run failed");
        const auto full = read(root / "full/result.json");
        require(full.at("status") == "completed", "Full run status");
        require(full.at("steps") == baseline.step_count(), "Worker changed step boundaries");
        require(full.at("validation").at("energy_balance_residual_j") == baseline.energy_balance_residual_j(),
                "Worker changed energy ledger");
        compare(baseline, last_sample(root / "full/observations.ndjson"));
        const auto original_result = bytes(root / "full/result.json");
        require(run("full", request) == 3, "Duplicate attempt was not rejected");
        require(bytes(root / "full/result.json") == original_result, "Duplicate overwrote result");

        auto sparse = request;
        sparse["observations"]["interval_s"] = 100.;
        require(run("sparse", sparse) == 0, "Sparse observation run failed");
        compare(baseline, last_sample(root / "sparse/observations.ndjson"));
        require(read(root / "sparse/result.json").at("steps") == baseline.step_count(),
                "Observation frequency changed dt");

        // Checkpoint/resume subtests use classic non-regional gas mode (regional
        // checkpointing is intentionally unqualified until explicitly qualified).
        {
            setenv("BATTERY_GAS_FREE_QUIET", "0", 1);
            battery::Simulation ckpt_baseline(battery::load_run((root / "scenario.json").string()));
            ckpt_baseline.run_to_end();
            auto ckpt_req = request;
            ckpt_req["save_final_checkpoint"] = true;
            int boundaries = 0;
            require(run("cancelled", ckpt_req, [&] { return ++boundaries == 3; }) == 130, "Cancellation failed");
            require(read(root / "cancelled/result.json").at("time_s") == .02,
                    "Cancellation not at outer boundary");
            auto resumed = ckpt_req;
            resumed["restart_from"] = "cancelled/checkpoint.json";
            require(run("resumed", resumed) == 0, "Resume failed");
            const auto resumed_result = read(root / "resumed/result.json");
            require(resumed_result.at("steps") == ckpt_baseline.step_count(), "Resume changed step count");
            compare(ckpt_baseline, last_sample(root / "resumed/observations.ndjson"));
            // Published checkpoint must itself restore the same committed state.
            battery::Simulation restored(battery::load_run((root / "scenario.json").string()));
            const auto checkpoint = read(root / "resumed/checkpoint.json");
            restored.restore_checkpoint(bytes(root / "resumed" / checkpoint.at("state_file").get<std::string>()),
                                        battery::job::physics_contract(parsed, scenario));
            compare(restored, last_sample(root / "resumed/observations.ndjson"));

            auto wrong_physics = resumed;
            wrong_physics["run_configuration"] = {{"isothermal_batteries", true}};
            require(run("wrong-physics", wrong_physics) == 2, "Incompatible physics resumed");
            auto wrong_build = read(root / "cancelled/checkpoint.json");
            wrong_build["build_id"] = "different-build";
            write(root / "cancelled/wrong-build.json", wrong_build);
            resumed["restart_from"] = "cancelled/wrong-build.json";
            require(run("wrong-build", resumed) == 2, "Incompatible build resumed");
            auto wrong_checksum = read(root / "cancelled/checkpoint.json");
            wrong_checksum["checksum_fnv1a64"] = "0000000000000000";
            write(root / "cancelled/wrong-checksum.json", wrong_checksum);
            resumed["restart_from"] = "cancelled/wrong-checksum.json";
            require(run("wrong-checksum", resumed) == 2, "Corrupt checkpoint resumed");
            unsetenv("BATTERY_GAS_FREE_QUIET");
        }

        auto limited = request;
        limited["limits"] = {{"max_steps", 1}};
        require(run("limited", limited) == 124, "Step budget ignored");
        limited["limits"] = {{"wall_time_s", 1e-12}};
        require(run("wall-limited", limited) == 124, "Wall budget ignored");
        auto malformed = request;
        malformed["schema_version"] = 99;
        require(run("invalid", malformed) == 2, "Invalid request status");
        require(read(root / "invalid/result.json").at("status") == "invalid_request",
                "Invalid result status");

        scenario["observations"] = {{"propagated", !baseline.propagated()}};
        write(root / "mismatch.json", scenario);
        auto mismatch = request;
        mismatch["scenario_path"] = "mismatch.json";
        require(run("mismatch", mismatch) == 0, "Expectation mismatch treated as solver failure");
        require(
            read(root / "mismatch/result.json").at("validation").at("scenario_expectations").at("status") ==
                "failed",
            "Expectation mismatch hidden");
        // 1. Path confinement: reject absolute paths and '..' traversal.
        for (const std::string& bad_path : {std::string("/etc/passwd"), std::string("../scenario.json"),
                                            std::string("sub/../../scenario.json")}) {
            auto traversal = request;
            traversal["scenario_path"] = bad_path;
            bool rejected = false;
            try {
                battery::job::parse_request(traversal, root);
            } catch (const std::exception&) {
                rejected = true;
            }
            require(rejected, "Path traversal was not rejected");
        }

        // 2. Preflight validation (--validate-only) and DoS limits.
        {
            write(root / "job.json", request);
            std::ostringstream out;
            require(battery::job::validate_only(root / "job.json", out) == 0, "validate_only failed on valid job");
            const auto summary = json::parse(out.str());
            require(summary.at("status") == "valid", "validate_only status");
            require(summary.at("preflight").at("battery_cells").get<std::uint64_t>() >= 1, "preflight battery_cells");
            require(summary.at("preflight").at("grid_voxels").get<std::uint64_t>() >= 1, "preflight grid_voxels");

            auto too_many_voxels = request;
            too_many_voxels["limits"] = {{"max_grid_voxels", 1}};
            write(root / "job.json", too_many_voxels);
            std::ostringstream out_bad;
            require(battery::job::validate_only(root / "job.json", out_bad) == 2, "max_grid_voxels not enforced");
            require(run("preflight-blocked", too_many_voxels) == 2, "execute did not enforce preflight limits");
        }

        // 3. Lossless compressed trajectory recording + save_final_checkpoint=false.
        {
            auto rec = request;
            rec["recording"] = {{"enabled", true}, {"interval_s", 0.01}};
            rec["save_final_checkpoint"] = false;
            require(run("recorded", rec) == 0, "Recorded run failed");
            const auto rec_result = read(root / "recorded/result.json");
            require(!fs::exists(root / "recorded/checkpoint.json"), "save_final_checkpoint=false still wrote checkpoint");
            require(fs::exists(root / "recorded/scene.json"), "scene.json missing");
            require(fs::exists(root / "recorded/trajectory.cbor.z"), "trajectory.cbor.z missing");
            const auto idx = read(root / "recorded/trajectory.index.json");
            require(idx.at("format") == "tungar-trajectory-v1", "trajectory index format");
            require(idx.at("codec") == "cbor-zlib", "trajectory index codec");
            const auto& offsets = idx.at("offsets");
            require(offsets.size() == idx.at("time_s").size() + 1 && offsets.size() >= 2, "trajectory index offsets");
            require(offsets.back().get<std::uint64_t>() == fs::file_size(root / "recorded/trajectory.cbor.z"),
                    "trajectory byte size mismatch");
            require(rec_result.at("artifacts").contains("trajectory"), "trajectory artifact missing");
        }

        // 4. Mixed lifecycle-to-3D mode (both safe_no_trigger and escalation into 3D CUDA).
        {
            auto mixed_safe = request;
            mixed_safe["mode"] = "mixed_lifecycle_to_3d";
            mixed_safe["save_final_checkpoint"] = false;
            mixed_safe["lifecycle"] = {{"max_cycles", 5},
                                       {"charge_current_a", 0.5},
                                       {"cycle_duration_s", 10.0},
                                       {"ambient_temperature_k", 260.0},
                                       {"heat_transfer_w_per_k", 50.0},
                                       {"runaway_window_s", 0.02},
                                       {"max_runaway_window_s", 0.04},
                                       {"relaxation_hold_s", 0.01}};
            require(run("mixed-safe", mixed_safe) == 0, "Mixed safe lifecycle failed");
            const auto mixed_res = read(root / "mixed-safe/result.json");
            require(mixed_res.at("mode") == "mixed_lifecycle_to_3d", "mixed mode mismatch");
            require(mixed_res.at("safety_outcome") == "safe_no_trigger", "expected safe_no_trigger");
            require(!mixed_res.at("runaway_triggered").get<bool>(), "unexpected runaway trigger");
            require(fs::exists(root / "mixed-safe/cycles.ndjson"), "cycles.ndjson missing");

            auto mixed_esc = request;
            mixed_esc["mode"] = "mixed_lifecycle_to_3d";
            mixed_esc["save_final_checkpoint"] = false;
            mixed_esc["lifecycle"] = {{"max_cycles", 5},
                                      {"charge_current_a", 1.0},
                                      {"cycle_duration_s", 60.0},
                                      {"runaway_window_s", 0.02},
                                      {"max_runaway_window_s", 0.04},
                                      {"relaxation_hold_s", 0.01}};
            require(run("mixed-escalated", mixed_esc) == 0, "Mixed escalated lifecycle failed");
            const auto esc_res = read(root / "mixed-escalated/result.json");
            require(esc_res.at("lifecycle").at("triggered_at_cycle").get<std::uint64_t>() >= 1,
                    "expected escalation cycle");
            require(fs::exists(root / "mixed-escalated/cycles.ndjson"), "escalated cycles.ndjson missing");
            require(fs::exists(root / "mixed-escalated/observations.ndjson"), "escalated observations.ndjson missing");

            // 5. Batch manufacturing-spread ensemble (N=8 packs) + per-cell cycle records
            auto ens_req = request;
            ens_req["mode"] = "lifecycle_only";
            ens_req["save_final_checkpoint"] = false;
            ens_req["lifecycle"] = {{"max_cycles", 12},
                                    {"charge_current_a", 0.5},
                                    {"cycle_duration_s", 10.0},
                                    {"ambient_temperature_k", 295.0},
                                    {"heat_transfer_w_per_k", 25.0},
                                    {"ensemble_runs", 8},
                                    {"capacity_spread_pct", 3.0},
                                    {"dcir_spread_pct", 10.0},
                                    {"cooling_spread_pct", 15.0},
                                    {"seed", 77}};
            require(run("lifecycle-ensemble", ens_req) == 0, "Lifecycle ensemble failed");
            const auto ens_res = read(root / "lifecycle-ensemble/result.json");
            require(ens_res.at("artifacts").at("ensemble") == "ensemble.json", "ensemble artifact missing");
            require(ens_res.at("lifecycle").at("ensemble").at("runs").get<int>() == 8, "ensemble run count mismatch");
            const auto ens_doc = read(root / "lifecycle-ensemble/ensemble.json");
            require(ens_doc.at("runs").size() == 8, "ensemble runs table mismatch");
            require(!ens_doc.at("bands").empty(), "ensemble bands empty");
            require(!ens_doc.at("cell_hotspots").empty(), "ensemble cell_hotspots empty");
            require(!ens_doc.at("worst_soh_cycles").empty(), "ensemble worst_soh_cycles empty");
            std::ifstream cyc_in(root / "lifecycle-ensemble/cycles.ndjson");
            std::string first_cyc_line;
            require(bool(std::getline(cyc_in, first_cyc_line)), "cycles.ndjson empty");
            const auto first_cyc = json::parse(first_cyc_line);
            require(first_cyc.contains("cell_ids") && first_cyc.contains("cell_temps_c") &&
                        first_cyc.contains("cell_soh"),
                    "cycles.ndjson missing per-cell lifecycle telemetry");
        }

        std::cout << "Worker contract: exact direct/resume trajectories, cancellation, limits, provenance,\n"
                     "duplicate protection, incompatible checkpoints, path confinement, preflight,\n"
                     "lossless trajectory recording, mixed lifecycle and separate expectations PASS\n"
                  << "Artifacts retained at " << root << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
