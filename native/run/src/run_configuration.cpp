#include "battery_native/run_configuration.hpp"
#include "battery_native/scenario_io.hpp"
#include <stdexcept>
#include <vector>

namespace battery {
namespace {
int gas_edge_color_count(std::size_t node_count, const std::vector<GasChannel>& channels) {
    std::vector<std::vector<bool>> occupied;
    for (const auto& ch : channels) {
        if (ch.from < 0 || ch.to < 0 || ch.from == ch.to ||
            static_cast<std::size_t>(ch.from) >= node_count ||
            static_cast<std::size_t>(ch.to) >= node_count)
            continue;
        int c = 0;
        for (; c < static_cast<int>(occupied.size()); ++c)
            if (!occupied[c][ch.from] && !occupied[c][ch.to])
                break;
        if (c == static_cast<int>(occupied.size()))
            occupied.emplace_back(node_count, false);
        occupied[c][ch.from] = occupied[c][ch.to] = true;
    }
    return static_cast<int>(occupied.size());
}
} // namespace

void validate_run_configuration(const RunConfiguration& configuration) {
    if (configuration.environment_mesh_scale < 1 || configuration.environment_mesh_scale > 8)
        throw std::invalid_argument("mesh-scale must be 1..8");
}

Scenario configure_run(Scenario scenario, const RunConfiguration& configuration) {
    validate_run_configuration(configuration);
    scenario.settings.monte_carlo_only = true;
    if (!scenario.gas_compartments.empty()) {
        auto& gas = scenario.gas_model;
        gas.split_transport = true;
        gas.cpu_local_transport = false;
        gas.cuda_kawasaki_transport = true;
        gas.cuda_batched_transport = true;
        gas.cuda_deterministic_transport = false;
        // Single unified gas solver: averaged network + implicit surface mixing + colored MC.
        gas.cuda_network_transport = true;
        gas.averaged_network_transport = true;
        gas.colored_kawasaki_transport = true;
        gas.implicit_network_mixing = true;
        gas.joint_gas_surface_mixing = gas.coupled_gas_films;
        if (gas.coupled_transport_interval_s < 0.025)
            gas.coupled_transport_interval_s = 0.025;
        // Statistical map banks subsample high-degree graphs (e.g. 100+ colors
        // in FSRI30) at fixed kawasaki_map_draws. When the full edge coloring
        // already fits within the draw budget, a complete shuffled color sweep
        // visits every edge exactly once, fuses local_pair_mixing into that
        // single traversal, and avoids oversampling compact modules.
        if (gas.kawasaki_map_bank_partitions > 0 && !scenario.gas_channels.empty()) {
            const int colors = gas_edge_color_count(scenario.gas_compartments.size(), scenario.gas_channels);
            if (colors > 0 && colors <= gas.kawasaki_map_draws)
                gas.kawasaki_map_bank_partitions = 0;
        }
    }
    if (configuration.environment_mesh_scale != 1)
        refine_environment_mesh(scenario, configuration.environment_mesh_scale);
    if (configuration.isothermal_batteries)
        for (auto& cell : scenario.cells)
            if (cell.is_battery)
                cell.isothermal = true;
    return scenario;
}

Scenario load_run(const std::string& path, const RunConfiguration& configuration) {
    return configure_run(load_scenario(path), configuration);
}
} // namespace battery
