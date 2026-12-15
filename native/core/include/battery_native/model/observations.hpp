#pragma once

// Layer 1 (Contract & Domain Specs): Macro-level bench observation snapshots
// produced by the simulation engine (cell summaries, interface summaries, events).

#include "battery_native/model/types.hpp"

#include <string>

namespace battery {

struct CellState {
    double temperature_k = 298.15;
    double damage = 0.0;
    CellMode mode = CellMode::Healthy;
    double runaway_started_s = -1.0;
    double released_energy_j = 0.0;
    double joule_energy_j = 0.0;
    double min_temperature_k = 298.15;
    double max_temperature_k = 298.15;
    double max_damage = 0.0;
    double spent_fraction = 0.0;
    double runaway_fraction = 0.0;
    double stored_energy_j = 0.0;
    double boundary_energy_out_j = 0.0;
    double heat_capacity_j_per_k = 0.0;
    double chemical_energy_remaining_j = 0.0;
    double ejected_chemical_energy_j = 0.0;
    double vent_heat_out_j = 0.0;
    double chemical_power_w = 0.0;
    double quenched_fraction = 0.0;
    double reversible_energy_j = 0.0;
};

struct InterfaceState {
    double l0_m = 0.0;
    double l_m = 0.0;
    double damage = 0.0;
    EdgePhase phase = EdgePhase::Low;
    double conductance_w_per_k = 0.0;
    double destroyed_fraction = 0.0;
};

struct EventRecord {
    double time_s = 0.0;
    std::string kind;
    std::string entity_id;
};

} // namespace battery
