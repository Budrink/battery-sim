// Repeatable full-core timing/convergence probe. No UI, fitting or input writes.
#include "battery_native/scenario_io.hpp"
#include "battery_native/simulation/simulation.hpp"
#include "battery_native/gas/transport/kawasaki_gas.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <cstdlib>
#include <iomanip>
#include <cuda_profiler_api.h>
#include <iterator>
using J = nlohmann::json;
int main(int argc, char** argv) {
    try {
        if (argc < 6 || argc > 8)
            throw std::runtime_error("SCENARIO END_TIME MAX_DT HEAT_MC GAS_MC [OUTPUT [SYNTHETIC_T_K]]");
        auto s = battery::load_scenario(argv[1]);
        const double duration = std::stod(argv[2]), cap = std::stod(argv[3]);
        if (!(duration > 0 && cap >= .005))
            throw std::runtime_error("Invalid diagnostic interval");
        s.settings.duration_s = duration;
        s.settings.max_dt_s = cap;
        if(const char* value=std::getenv("BATTERY_BENCHMARK_MAP_PARTITIONS"))
            s.gas_model.kawasaki_map_bank_partitions=std::stoi(value);
        if(const char* value=std::getenv("BATTERY_BENCHMARK_MAP_DRAWS"))
            s.gas_model.kawasaki_map_draws=std::stoi(value);
        if (const char* budget = std::getenv("BATTERY_BENCHMARK_GAS_SWEEPS")) {
            std::size_t used = 0;
            s.gas_model.kawasaki_max_transport_sweeps = std::stoi(budget, &used);
            if (used != std::string(budget).size())
                throw std::runtime_error("Invalid benchmark gas sweep budget");
        }
        s.settings.minimum_dt_s = std::min(s.settings.minimum_dt_s, cap);
        if (argc == 8) {
            const double temperature = std::stod(argv[7]);
            for (auto& c : s.cells) {
                c.initial_temperature_k = temperature;
                c.initial_temperature_field_k.clear();
            }
            for (auto& g : s.gas_compartments) {
                g.initial_temperature_k = temperature;
                if (g.owner_cell < 0)
                    g.initial_chemical_j = 5e6 * g.initial_mass_kg;
            }
        }
        battery::Simulation sim(s);
        battery::kawasaki::Network topology;
        topology.initial.resize(s.gas_compartments.size(), {1., 300000., 1.});
        for (const auto& c : s.gas_channels)
            topology.edges.push_back({c.from, c.to});
        battery::kawasaki::schedule(topology);
        sim.set_thermal_monte_carlo(std::stoi(argv[4]));
        sim.set_colored_kawasaki(std::stoi(argv[5]));
        // Bind restarts to the unchanged input, numerical cap and solver modes.
        // Only the requested endpoint may differ; never project across meshes.
        std::ifstream input(argv[1]);
        J restart_contract = J::parse(input);
        restart_contract["benchmark_runtime"] = {{"max_dt", cap}, {"heat_mc", argv[4]},
            {"gas_mc", argv[5]}, {"synthetic_temperature", argc == 8 ? argv[7] : "none"}};
        restart_contract["benchmark_runtime"]["gas_sweep_budget"] = s.gas_model.kawasaki_max_transport_sweeps;
        restart_contract["benchmark_runtime"]["map_partitions"] = s.gas_model.kawasaki_map_bank_partitions;
        restart_contract["benchmark_runtime"]["map_draws"] = s.gas_model.kawasaki_map_draws;
        const auto restart_token = restart_contract.dump();
        if (const char* path = std::getenv("BATTERY_BENCHMARK_RESTORE")) {
            std::ifstream file(path, std::ios::binary);
            if (!file) throw std::runtime_error("Cannot read benchmark checkpoint");
            const std::string bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
            sim.restore_checkpoint(bytes, restart_token);
        }
        const double start_time = sim.time_s();
        const auto start_steps = sim.step_count();
        if (!(duration > start_time)) throw std::runtime_error("Endpoint must follow checkpoint time");
        std::ofstream trace;
        if (const char* path = std::getenv("BATTERY_BENCHMARK_TRACE")) {
            trace.open(path);
            if (!trace) throw std::runtime_error("Cannot create trajectory CSV");
            trace << std::setprecision(15)
                  << "time_s,battery,temperature_k,maximum_k,released_j,open_area_m2,open_patches,max_pore_pressure_pa,gas_released_j\n";
        }
        double next_sample = 0.;
        const auto sample = [&] {
            if (!trace.is_open() || sim.time_s() + 1e-9 < next_sample) return;
            const auto state = sim.process_diagnostics();
            double gas_released = 0.;
            for (const auto& g : state.gas) gas_released += g.released_energy_j;
            for (std::size_t i = 0; i < s.cells.size(); ++i) {
                if (!s.cells[i].is_battery) continue;
                double area = 0., pressure = 0.; int opened = 0;
                for (std::size_t j = 0; j < s.gas_channels.size(); ++j) {
                    const auto& ch = s.gas_channels[j];
                    if (ch.rupture && ch.shell_object >= 0 &&
                        s.cells[ch.shell_object].shell_contents_id == s.cells[i].id) {
                        area += state.channels[j].effective_area_m2;
                        opened += state.channels[j].opening_fraction > 0.;
                    }
                }
                for (std::size_t j = 0; j < s.gas_compartments.size(); ++j)
                    if (s.gas_compartments[j].owner_cell == int(i) || s.gas_compartments[j].thermal_cell == int(i))
                        pressure = std::max(pressure, state.gas[j].pressure_pa);
                const auto& c = sim.cells()[i];
                trace << sim.time_s() << ',' << s.cells[i].id << ',' << c.temperature_k << ','
                      << c.max_temperature_k << ',' << c.released_energy_j << ',' << area << ','
                      << opened << ',' << pressure << ',' << gas_released << '\n';
            }
            trace.flush();
            next_sample = sim.time_s() + 5.;
        };
        sample();
        const bool profile_cuda = std::getenv("BATTERY_BENCHMARK_PROFILE");
        if (profile_cuda && cudaProfilerStart() != cudaSuccess) throw std::runtime_error("Profiler start failed");
        const auto started = std::chrono::steady_clock::now();
        auto progress = started;
        while (sim.time_s() < duration - 1e-10) {
            const bool progressed = std::getenv("BATTERY_BENCHMARK_HOST_STEPS")
                ? sim.step(std::min(cap, duration-sim.time_s())) : sim.advance_batch(32);
            if (!progressed)
                throw std::runtime_error("Stopped before endpoint");
            sample();
            const auto now = std::chrono::steady_clock::now();
            if (std::chrono::duration<double>(now - progress).count() > 10) {
                std::cerr << "t=" << sim.time_s() << '/' << duration << " dt=" << sim.last_dt_s() << '\n';
                progress = now;
            }
        }
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        if (profile_cuda) cudaProfilerStop();
        next_sample = 0.; sample();
        const auto p = sim.profile();
        const auto d = sim.process_diagnostics();
        std::vector<std::vector<int>> film_neighbors(sim.thermal_mesh().volumes.size());
        for (const auto& patch : sim.thermal_mesh().gas_patches) {
            auto& row = film_neighbors[patch.volume];
            if (std::find(row.begin(), row.end(), patch.compartment) == row.end()) row.push_back(patch.compartment);
        }
        J film_degrees = J::object();
        for (const auto& row : film_neighbors) {
            const auto key = std::to_string(row.size());
            film_degrees[key] = film_degrees.value(key, 0) + 1;
        }
        int active_colors = 0;
        for (const auto& color : topology.colors) {
            bool active = false;
            for (int e : color)
                active |= d.channels[e].open && d.channels[e].effective_area_m2 > 0.;
            active_colors += active;
        }
        J out{{"scenario", argv[1]},
              {"synthetic", argc == 8},
              {"time_s", sim.time_s()},
              {"start_time_s", start_time},
              {"steps", sim.step_count() - start_steps},
              {"wall_s", wall},
              {"realtime", (sim.time_s() - start_time) / wall},
              {"heat_mc", sim.thermal_monte_carlo()},
              {"gas_mc", sim.colored_kawasaki()},
              {"thermal_nodes", sim.thermal_mesh().volumes.size()},
              {"gas_nodes", s.gas_compartments.size()},
              {"gas_colors", topology.colors.size()},
              {"solid_film_degrees", film_degrees},
              {"mix_iterations", p.gas_last_mixing_iterations},
              {"last_mc_saturated_visits", p.gas_last_mc_saturated_visits},
              {"gas_sweep_budget", s.gas_model.kawasaki_max_transport_sweeps},
              {"map_partitions",s.gas_model.kawasaki_map_bank_partitions},
              {"map_draws",s.gas_model.kawasaki_map_draws},
              {"last_mc_transport_sweeps", p.gas_last_mc_transport_sweeps},
              {"last_mc_requested_sweeps", p.gas_last_mc_requested_sweeps},
              {"last_gas_reaction_intervals", p.gas_last_reaction_intervals},
              {"last_gas_reaction_step_s", p.gas_last_reaction_step_s},
              {"gas_coupling_window_s", s.gas_model.coupled_transport_interval_s},
              {"active_colors", active_colors},
              {"prepare_s", p.prepare_s},
              {"device_batch_launches", p.device_batch_launches},
              {"device_batch_steps", p.device_batch_steps},
              {"gas_s", p.cuda_gas_s},
              {"gas_timing_kind", "host enqueue time; use CUDA events/profile for device execution"},
              {"retries", p.split_step_retries},
              {"thermal_residual_j", d.thermal_residual_j},
              {"mass_residual_kg", d.mass_residual_kg},
              {"chemical_residual_j", d.chemical_residual_j},
              {"oxygen_residual_kg", d.oxidizer_residual_kg}};
        out["batteries"] = J::array();
        for (std::size_t i = 0; i < s.cells.size(); ++i)
            if (s.cells[i].is_battery) {
                const auto& c = sim.cells()[i];
                out["batteries"].push_back({{"id", s.cells[i].id},
                                            {"temperature_k", c.temperature_k},
                                            {"maximum_k", c.max_temperature_k},
                                            {"released_j", c.released_energy_j}});
            }
        int opened = 0;
        for (std::size_t i = 0; i < s.gas_channels.size(); ++i)
            opened += s.gas_channels[i].rupture && d.channels[i].opening_fraction > 0.;
        out["opened_patches"] = opened;
        if (std::getenv("BATTERY_BENCHMARK_FULL_STATE")) {
            out["gas_state"] = J::array();
            for (const auto& g : d.gas)
                out["gas_state"].push_back({g.mass_kg,g.temperature_k,g.pressure_pa,g.energy_j,
                    g.chemical_j,g.oxidizer_kg,g.vapor_kg,g.latent_j,g.released_energy_j});
            out["thermal_state"] = J::array();
            for (const auto& t : sim.thermal_states())
                out["thermal_state"].push_back({t.temperature_k,t.stored_energy_j,t.damage,
                    t.chemical_power_w,t.chemical_energy_remaining_j});
            out["channel_state"] = J::array();
            for (const auto& c : d.channels)
                out["channel_state"].push_back({c.opening_fraction,c.transferred_kg,
                    c.transferred_energy_j,c.transferred_chemical_j,c.mixed_mass_kg});
        }
        if (std::abs(d.mass_residual_kg) > 1e-9 || std::abs(d.thermal_residual_j) > 1e-4 ||
            std::abs(d.chemical_residual_j) > 1e-4 || std::abs(d.oxidizer_residual_kg) > 1e-9)
            throw std::runtime_error("Diagnostic conservation failed");
        if (const char* path = std::getenv("BATTERY_BENCHMARK_CHECKPOINT")) {
            const auto bytes = sim.save_checkpoint(restart_token);
            std::ofstream checkpoint(path, std::ios::binary);
            checkpoint.write(bytes.data(), bytes.size());
            if (!checkpoint) throw std::runtime_error("Cannot save benchmark checkpoint");
        }
        if (argc >= 7) {
            std::ofstream file(argv[6]);
            file << out.dump(2) << '\n';
            if (!file)
                throw std::runtime_error("Cannot save diagnostic output");
        }
        out.erase("batteries");
        out.erase("gas_state");out.erase("thermal_state");out.erase("channel_state");
        std::cout << out.dump() << '\n';
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
