// Trace the actual native finite-volume cylinder, including its physical casing.
// No sensor temperature is imposed on the contents. Output is a diagnostic,
// not a recording format or a second implementation of the thermal solver.
#include "battery_native/scenario_io.hpp"
#include "battery_native/simulation/simulation.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

using nlohmann::json;
int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::runtime_error("thermal_replay SCENARIO OUTPUT.json");
        { std::ifstream existing(argv[2]);
          if (existing.good()) throw std::runtime_error("Refusing to overwrite a prior replay"); }
        auto scenario = battery::load_scenario(argv[1]);
        battery::Simulation sim(scenario);
        // Reproducible reference transport, same finite-volume laws and CUDA
        // source kernels as live. MC transport is checked separately.
        sim.set_thermal_monte_carlo(false);
        const auto& mesh = sim.thermal_mesh();
        json result{{"device",sim.device_name()}, {"scenario",argv[1]},
                    {"objects",json::array()}, {"volumes",json::array()},
                    {"links",json::array()}, {"samples",json::array()}};
        for (const auto& c : scenario.cells)
            result["objects"].push_back({{"id",c.id}, {"shell_contents_id",c.shell_contents_id},
                {"capacity_j_per_k",c.heat_capacity_j_per_k}});
        for (const auto& v : mesh.volumes)
            result["volumes"].push_back({{"object",v.object}, {"capacity_j_per_k",v.capacity_j_per_k},
                {"volume_m3",v.physical_volume_m3},
                {"center_m",{v.local_center_m.x,v.local_center_m.y,v.local_center_m.z}}});
        const auto sample = [&]() {
            json row{{"time_s",sim.time_s()}, {"temperature_k",json::array()},
                     {"joule_j",sim.joule_energy_j()}, {"reversible_j",sim.reversible_energy_j()},
                     {"stored_j",sim.stored_energy_j()},
                     {"thermal_residual_j",sim.energy_balance_residual_j()}};
            for (const auto& s : sim.thermal_states()) row["temperature_k"].push_back(s.temperature_k);
            result["samples"].push_back(std::move(row));
        };
        sample();
        double next = std::min(scenario.settings.output_interval_s,scenario.settings.duration_s);
        bool exported = false;
        while (sim.time_s() < scenario.settings.duration_s - 1e-9) {
            if (!sim.step(std::min(next-sim.time_s(),scenario.settings.duration_s-sim.time_s())))
                throw std::runtime_error("Thermal replay stopped before endpoint");
            if (!exported) {
                const auto states = sim.thermal_link_states();
                for (std::size_t i=0;i<mesh.links.size();++i) {
                    const auto& e=mesh.links[i];
                    result["links"].push_back({{"a",e.a},{"b",e.b},
                        {"boundary",e.boundary_index},{"g_w_per_k",states[i].conductance_w_per_k},
                        {"series_resistance_k_per_w",e.series_resistance_k_per_w}});
                }
                exported = true;
            }
            if (std::abs(sim.energy_balance_residual_j()) > 1e-5)
                throw std::runtime_error("Thermal replay violates energy conservation");
            if (sim.time_s() >= next - 1e-9) {
                sample();
                next=std::min(next+scenario.settings.output_interval_s,scenario.settings.duration_s);
            }
        }
        result["steps"]=sim.step_count();
        double relative_change=0.;
        const auto final_links=sim.thermal_link_states();
        for(std::size_t i=0;i<final_links.size();++i) {
            const double initial=result["links"][i]["g_w_per_k"];
            relative_change=std::max(relative_change,std::abs(final_links[i].conductance_w_per_k-initial)/
                                    std::max(1e-30,std::abs(initial)));
        }
        result["max_final_relative_conductance_change"]=relative_change;
        std::ofstream output(argv[2]); output << result.dump(2) << '\n';
        if (!output) throw std::runtime_error("Cannot write replay");
        std::cout << mesh.volumes.size() << " thermal volumes; " << sim.step_count()
                  << " CUDA steps; residual=" << sim.energy_balance_residual_j() << " J\n";
    } catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
