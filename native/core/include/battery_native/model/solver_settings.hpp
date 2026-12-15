#pragma once

// Layer 1 (Contract & Domain Specs): Global numerical integration settings
// and modular physics switches.

#include "battery_native/model/physics_modules.hpp"

namespace battery {

struct SimulationSettings {
    // Run adapters lock production runs to MC. False is reserved for native
    // numerical reference fixtures, not a user-selectable transport mode.
    bool monte_carlo_only = false;
    double duration_s = 1.0;
    double max_dt_s = 0.01;
    double output_interval_s = 0.1;
    double stability_factor = 0.2;
    double step_interval_s = 0.0; // outer step; 0 preserves legacy max_dt_s cadence
    double minimum_dt_s = 0.;     // opt-in coarse integration; accuracy floor, NOT a conduction CFL override
    PhysicsModules modules;       // modular physics switches (all enabled by default)
};

} // namespace battery
