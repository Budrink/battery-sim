#include "battery_native/scenario_io.hpp"
#include "battery_native/simulation/simulation.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <csignal>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>

// Conditioned, full-physics comparison of production gas backends. No material
// fitting, synthetic ignition, geometry remapping or partial inventory restart.
using namespace battery;
using J = nlohmann::json;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
volatile std::sig_atomic_t interrupted = 0;
void interrupt(int) {
    interrupted = 1;
}
std::string read(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("Cannot read " + path.string());
    return {(std::istreambuf_iterator<char>(file)), {}};
}
void write(const fs::path& path, const std::string& bytes) {
    const auto temporary = path.string() + ".tmp";
    {
        std::ofstream file(temporary, std::ios::binary);
        file.write(bytes.data(), bytes.size());
        if (!file)
            throw std::runtime_error("Cannot write " + temporary);
    }
    fs::rename(temporary, path);
}
bool breached(const Scenario& s, const ProcessDiagnostics& d) {
    for (std::size_t e = 0; e < s.gas_channels.size(); ++e)
        if (s.gas_channels[e].rupture &&
            (d.channels[e].opening_fraction > 1e-10 || std::abs(d.channels[e].transferred_kg) > 1e-12))
            return true;
    return false;
}
void check_balances(const ProcessDiagnostics& d) {
    if (std::abs(d.mass_residual_kg) > 1e-8 || std::abs(d.oxidizer_residual_kg) > 1e-8 ||
        std::abs(d.thermal_residual_j) > .01 || std::abs(d.chemical_residual_j) > .01)
        throw std::runtime_error("Full-physics conservation failure");
    for (const auto& g : d.gas)
        if (!(std::isfinite(g.temperature_k) && g.temperature_k > 0. && g.mass_kg > 0. &&
              g.chemical_j >= 0. && g.oxidizer_kg >= 0.))
            throw std::runtime_error("Invalid gas inventory");
}
J observe(const Simulation& sim, const ProcessDiagnostics& d, double film_heat) {
    J r = {{"time_s", sim.time_s()},
           {"film_heat_j", film_heat},
           {"mass_residual_kg", d.mass_residual_kg},
           {"thermal_residual_j", d.thermal_residual_j},
           {"chemical_residual_j", d.chemical_residual_j},
           {"oxidizer_residual_kg", d.oxidizer_residual_kg},
           {"escaped_mass_kg", d.escaped_mass_kg},
           {"escaped_energy_j", d.escaped_energy_j},
           {"escaped_chemical_j", d.escaped_chemical_j},
           {"gas_kinetic_j", d.gas_kinetic_j},
           {"cells", J::array()},
           {"gas", J::array()},
           {"ruptures", J::array()}};
    for (const auto& c : sim.cells())
        r["cells"].push_back({c.temperature_k, c.stored_energy_j, c.released_energy_j, c.runaway_fraction,
                              c.runaway_started_s});
    for (const auto& g : d.gas)
        r["gas"].push_back({g.mass_kg, g.energy_j, g.chemical_j, g.oxidizer_kg, g.released_energy_j,
                            g.temperature_k, g.pressure_pa, g.consumed_oxidizer_kg});
    double gas_mass = 0., gas_energy = 0., r3 = 0., oxygen = 0., pressure = 0., gas_temperature = 0.;
    for (const auto& g : d.gas) {
        gas_mass += g.mass_kg;
        gas_energy += g.energy_j;
        r3 += g.released_energy_j;
        oxygen += g.consumed_oxidizer_kg;
        pressure = std::max(pressure, g.pressure_pa);
        gas_temperature = std::max(gas_temperature, g.temperature_k);
    }
    r["summary"] = {{"gas_mass_kg", gas_mass},     {"gas_energy_j", gas_energy},
                    {"r3_released_j", r3},         {"oxygen_consumed_kg", oxygen},
                    {"max_pressure_pa", pressure}, {"max_gas_temperature_k", gas_temperature}};
    for (std::size_t e = 0; e < d.channels.size(); ++e)
        if (sim.scenario().gas_channels[e].rupture) {
            const auto& c = d.channels[e];
            r["ruptures"].push_back({e, c.opening_fraction, c.transferred_kg, c.transferred_energy_j,
                                     c.transferred_chemical_j, c.fracture_work_j});
        }
    return r;
}
int main(int argc, char** argv) {
    fs::path output;
    bool created = false;
    std::signal(SIGTERM, interrupt);
    std::signal(SIGINT, interrupt);
    try {
        if (argc < 4)
            throw std::runtime_error("Usage: gas_cascade_audit SCENARIO OUT prepare [RESTART]\n"
                                     "  or SCENARIO OUT run RESTART network|mc SEED REFINEMENT DURATION "
                                     "WALL_LIMIT SAMPLE_SPACING");
        const fs::path input = argv[1];
        output = argv[2];
        if (fs::exists(output))
            throw std::runtime_error("Output directory already exists");
        fs::create_directories(output);
        created = true;
        const auto source = read(input);
        const std::string contract = "gas-cascade-audit-v1\n" + source;
        const bool hot_capture = std::string(argv[3]) == "prepare-hot";
        const bool prepare = std::string(argv[3]) == "prepare" || hot_capture;
        if (prepare && argc != 4 && argc != 5)
            throw std::runtime_error("Invalid prepare arguments");
        if (!prepare && (std::string(argv[3]) != "run" || argc != 11))
            throw std::runtime_error("Invalid run arguments");
        const bool mc = !prepare && std::string(argv[5]) == "mc";
        if (!prepare && !mc && std::string(argv[5]) != "network")
            throw std::runtime_error("Unknown gas method");
        const auto seed = prepare ? 20261110ULL : std::stoull(argv[6]);
        const double refinement = prepare ? 1. : std::stod(argv[7]);
        const double duration = prepare ? 0. : std::stod(argv[8]);
        const double wall_limit = prepare ? 300. : std::stod(argv[9]);
        // Last argument is observation spacing; it does not split physical steps.
        const double spacing = prepare ? 5. : std::stod(argv[10]);
        if (!(refinement > 0. && refinement <= 1. && wall_limit > 0. && spacing > 0. &&
              (prepare || duration > 0.)))
            throw std::runtime_error("Invalid positive controls");
        auto s = load_scenario(input.string());
        s.gas_model.kawasaki_seed = seed;
        // Numerical refinement only; unchanged outer floor and material laws.
        s.gas_model.max_fraction_per_step *= refinement;
        s.gas_model.coupled_transport_interval_s *= refinement;
        Simulation sim(s);
        bool identical = false;
        if (argc > 4) {
            const auto bytes = read(argv[4]);
            sim.restore_checkpoint(bytes, contract);
            identical = sim.save_checkpoint(contract) == bytes;
            if (!identical)
                throw std::runtime_error("Restart changed the common initial state");
        }
        if (!prepare && argc <= 4)
            throw std::runtime_error("Suffix requires a checkpoint");
        if (sim.thermal_monte_carlo())
            throw std::runtime_error("Thermal MC confounds gas audit");
        const double start_time = sim.time_s();
        sim.set_colored_kawasaki(mc);
        if (!prepare)
            sim.runtime().max_dt_s = .005;
        const double end_time = prepare ? s.settings.duration_s : start_time + duration;
        if (end_time > s.settings.duration_s + 1e-8)
            throw std::runtime_error("Suffix exceeds scenario duration");
        J metadata = {
            {"scenario", fs::absolute(input).string()},
            {"mode", prepare ? "prepare" : "suffix"},
            {"gas_method", mc ? "mc" : "network"},
            {"seed", seed},
            {"refinement", refinement},
            {"start_time_s", start_time},
            {"target_time_s", end_time},
            {"initial_state_identical", identical},
            {"directional_memory", s.gas_model.directional_inertia},
            {"minimum_dt_s", s.settings.minimum_dt_s},
            {"outer_max_dt_s", sim.runtime().max_dt_s},
            {"full_warmup_validation", false},
            {"cell_columns",
             {"temperature_k", "stored_energy_j", "released_r2_j", "runaway_fraction", "runaway_started_s"}},
            {"gas_columns",
             {"mass_kg", "energy_j", "chemical_j", "oxygen_kg", "released_r3_j", "temperature_k",
              "pressure_pa", "consumed_oxygen_kg"}},
            {"cells", J::array()},
            {"gas", J::array()}};
        for (const auto& c : s.cells)
            metadata["cells"].push_back({{"id", c.id},
                                         {"battery", c.is_battery},
                                         {"shell_contents_id", c.shell_contents_id},
                                         {"position_m", {c.position_m.x, c.position_m.y, c.position_m.z}}});
        for (const auto& g : s.gas_compartments)
            metadata["gas"].push_back({{"id", g.id}, {"owner_cell", g.owner_cell}});
        write(output / "manifest.json", metadata.dump(2));
        write(output / "scenario.json", source);
        std::ofstream observations(output / "observations.ndjson");
        auto d = sim.process_diagnostics();
        if (prepare && !hot_capture && breached(s, d))
            throw std::runtime_error("Prepare restart is already breached");
        double film_heat = 0., next_sample = start_time, sealed_time = start_time;
        auto sealed = prepare ? sim.save_checkpoint(contract) : std::string{};
        const auto begin = Clock::now();
        auto last_progress = begin, last_checkpoint = begin;
        std::string status = "running";
        auto sample = [&] {
            observations << observe(sim, d, film_heat).dump() << '\n';
            observations.flush();
        };
        sample();
        next_sample += spacing;
        while (sim.time_s() < end_time - 1e-9 && !sim.finished()) {
            if (interrupted) {
                status = "interrupted";
                break;
            }
            if (!sim.step())
                break;
            const auto heat = sim.last_gas_film_heat_j();
            film_heat += std::accumulate(heat.begin(), heat.end(), 0.);
            d = sim.process_diagnostics();
            check_balances(d);
            double r3 = 0.;
            for (const auto& g : d.gas) r3 += g.released_energy_j;
            if (prepare && (hot_capture ? r3 >= 100. : breached(s, d))) {
                write(output / (hot_capture ? "pre-active.bin" : "pre-rupture.bin"), sealed);
                metadata["checkpoint_time_s"] = sealed_time;
                metadata[hot_capture ? "r3_100j_reached_s" : "first_rupture_s"] = sim.time_s();
                status = hot_capture ? "active_phase_captured" : "pre_rupture_captured";
                break;
            }
            if (sim.time_s() >= next_sample) {
                sample();
                next_sample = sim.time_s() + spacing;
                if (prepare) {
                    sealed = sim.save_checkpoint(contract);
                    sealed_time = sim.time_s();
                }
            }
            const auto now = Clock::now();
            const double wall = std::chrono::duration<double>(now - begin).count();
            if (std::chrono::duration<double>(now - last_progress).count() > 5.) {
                J progress = {{"status", "running"},
                              {"time_s", sim.time_s()},
                              {"wall_s", wall},
                              {"speed", (sim.time_s() - start_time) / wall},
                              {"max_temperature_k", sim.max_temperature_k()}};
                write(output / "status.json", progress.dump(2));
                std::cout << progress.dump() << std::endl;
                last_progress = now;
            }
            if (std::chrono::duration<double>(now - last_checkpoint).count() > 20.) {
                write(output / "resume.bin", sim.save_checkpoint(contract));
                last_checkpoint = now;
            }
            if (wall > wall_limit) {
                status = "wall_budget";
                break;
            }
        }
        if (status == "running")
            status = prepare ? "no_rupture" : "complete";
        sample();
        write(output / "end-state.bin", sim.save_checkpoint(contract));
        metadata["status"] = status;
        metadata["time_s"] = sim.time_s();
        metadata["wall_s"] = std::chrono::duration<double>(Clock::now() - begin).count();
        metadata["film_heat_j"] = film_heat;
        metadata["events"] = J::array();
        for (const auto& e : sim.events())
            if (e.time_s >= start_time)
                metadata["events"].push_back({e.time_s, e.kind, e.entity_id});
        write(output / "result.json", metadata.dump(2));
        write(output / "status.json", metadata.dump(2));
        std::cout << J{{"status", status}, {"time_s", sim.time_s()}, {"wall_s", metadata["wall_s"]}}.dump()
                  << std::endl;
        return 0;
    } catch (const std::exception& e) {
        if (created && !fs::exists(output / "result.json"))
            write(output / "failure.json", J{{"status", "failed"}, {"reason", e.what()}}.dump(2));
        std::cerr << e.what() << '\n';
        return 1;
    }
}
