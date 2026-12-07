#pragma once
#include "battery_native/data/visual_frame.hpp"
#include "battery_native/mechanics/shell_opening.hpp"
#include <algorithm>

namespace battery::ui {
// Presentation of the configured initial conditions, not an evolved solver state.
// In particular, this does not perform gas/solid equilibration or create CUDA state.
inline VisualFrame initial_preview_frame(const Scenario& scenario, const ThermalMesh& mesh) {
    VisualFrame frame;
    frame.cells.resize(scenario.cells.size());
    frame.interfaces.resize(scenario.interfaces.size());
    frame.samples.reserve(mesh.volumes.size());
    std::vector<double> capacity(scenario.cells.size(), 0.), temperature_sum(scenario.cells.size(), 0.);
    std::vector<bool> initialized(scenario.cells.size(), false);
    struct MechanicalInit { int order = -1; double damage = 0.; };
    std::vector<MechanicalInit> global(scenario.cells.size()), local(mesh.volumes.size());
    for (std::size_t i = 0; i < scenario.gas_channels.size(); ++i) {
        const auto& channel = scenario.gas_channels[i];
        if (!channel.opening.enabled || channel.shell_object < 0 ||
            std::size_t(channel.shell_object) >= scenario.cells.size()) continue;
        MechanicalInit value{int(i), channel.opening.initial_mechanical_damage};
        if (channel.shell_thermal_volume < 0) global[channel.shell_object] = value;
        else {
            const auto j = std::size_t(mesh.object_offsets.at(channel.shell_object) + channel.shell_thermal_volume);
            if (j < local.size() && mesh.volumes[j].object == channel.shell_object) local[j] = value;
        }
    }
    for (std::size_t i = 0; i < mesh.volumes.size(); ++i) {
        const auto& volume = mesh.volumes[i];
        const auto& config = scenario.cells.at(volume.object);
        const auto mechanical = local[i].order > global[volume.object].order ? local[i] : global[volume.object];
        const double damage = shell_material_damage({mechanical.damage, mechanical.damage, config.initial_damage}, 0.);
        const double activation = config.runaway_pulse.profile == RunawayProfile::Kinetic
                                      ? config.reaction_kinetics.activation_damage : 1.;
        const auto mode = damage >= activation ? (config.is_battery ? CellMode::Runaway : CellMode::Spent)
                                              : CellMode::Healthy;
        frame.samples.push_back({float(volume.initial_temperature_k),
                                 float(1. - (1. - config.aging_fraction) * (1. - damage)),
                                 mode == CellMode::Spent ? 1.f : 0.f, 0.f});
        auto& cell = frame.cells[volume.object];
        capacity[volume.object] += volume.capacity_j_per_k;
        temperature_sum[volume.object] += volume.initial_temperature_k * volume.capacity_j_per_k;
        if (!initialized[volume.object]) {
            cell.min_temperature_k = cell.max_temperature_k = volume.initial_temperature_k;
            initialized[volume.object] = true;
        }
        cell.min_temperature_k = std::min(cell.min_temperature_k, volume.initial_temperature_k);
        cell.max_temperature_k = std::max(cell.max_temperature_k, volume.initial_temperature_k);
        cell.max_damage = std::max(cell.max_damage, damage);
        if (mode != CellMode::Healthy) cell.mode = mode;
    }
    for (std::size_t i = 0; i < frame.cells.size(); ++i) {
        auto& cell = frame.cells[i];
        cell.temperature_k = capacity[i] > 0 ? temperature_sum[i] / capacity[i] : scenario.cells[i].initial_temperature_k;
        cell.heat_capacity_j_per_k = capacity[i];
    }
    for (const auto& link : mesh.links)
        if (link.interface_index >= 0 && std::size_t(link.interface_index) < frame.interfaces.size())
            frame.interfaces[link.interface_index] = link.initial;
    frame.process.gas.resize(scenario.gas_compartments.size());
    frame.process.channels.resize(scenario.gas_channels.size());
    for (std::size_t i = 0; i < scenario.gas_compartments.size(); ++i) {
        const auto& c = scenario.gas_compartments[i];
        auto& g = frame.process.gas[i];
        g.temperature_k = c.initial_temperature_k;
        g.mass_kg = c.initial_mass_kg;
        g.chemical_j = c.initial_chemical_j;
        g.free_volume_m3 = c.volume_m3;
        g.oxidizer_kg = c.initial_mass_kg * c.initial_oxidizer_mass_fraction;
        g.pressure_pa = c.initial_mass_kg * scenario.gas_model.specific_r_j_per_kg_k * c.initial_temperature_k / c.volume_m3;
    }
    return frame;
}
} // namespace battery::ui
