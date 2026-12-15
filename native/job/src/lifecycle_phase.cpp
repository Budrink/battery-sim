// Layer 5 (Worker Job Adapter): Accelerated electrochemical/thermal lifecycle
// cycling phase delegating to the unified native battery::LifecycleSolver.

#include "runner_internal.hpp"
#include "battery_native/lifecycle/lifecycle_solver.hpp"

#include <algorithm>
#include <fstream>

namespace battery::job::detail {

LifecycleResult run_lifecycle_phase(Scenario& scenario, const LifecycleConfig& lc,
                                    const std::filesystem::path& output_dir,
                                    const std::function<bool()>& stop) {
    using nlohmann::json;

    LifecycleSolver solver;
    LifecycleSolverConfig cfg;
    solver.bind_scenario(scenario, cfg);

    cfg.max_cycles = static_cast<int>(std::min<std::uint64_t>(lc.max_cycles, 1000000ULL));
    if (lc.charge_current_a > 0.) cfg.charge_current_a = float(lc.charge_current_a);
    if (lc.discharge_current_a > 0.) cfg.discharge_current_a = float(lc.discharge_current_a);
    else cfg.discharge_current_a = cfg.charge_current_a;
    cfg.station_power_kw = 0.f;
    const double half_cycle_min = std::max(1.0, (0.5 * lc.cycle_duration_s) / 60.0);
    cfg.charge_window_min = float(half_cycle_min);
    cfg.discharge_rest_min = float(half_cycle_min);
    cfg.bms_derating_enabled = false;
    cfg.busbar_fault_enabled = false;
    cfg.stop_on_runaway = true;

    double amb_k = lc.ambient_temperature_k;
    if (!(amb_k > 0.)) {
        for (const auto& c : scenario.cells)
            if (c.is_battery) { amb_k = c.initial_temperature_k; break; }
    }
    if (!(amb_k > 0.)) amb_k = 298.15;
    cfg.inlet_temp_c = float(amb_k - 273.15);
    cfg.ambient_temp_c = float(amb_k - 273.15);
    cfg.fluid = FluidPreset::AirOnly;
    cfg.flow_rate_l_min = 0.f;
    cfg.explicit_cell_conductance_w_k =
        lc.heat_transfer_w_per_k > 0. ? float(lc.heat_transfer_w_per_k) : 0.05f;

    // Preserve any pre-existing aging_fraction on the input contract for cloud batch jobs
    double max_init_age = 0.;
    for (const auto& c : scenario.cells)
        if (c.is_battery)
            max_init_age = std::max(max_init_age, std::clamp(c.initial_damage + c.aging_fraction, 0., 0.5));
    cfg.initial_aging_pct = float(max_init_age * 100.0);

    solver.reset(scenario, cfg);

    std::ofstream cycles_out;
    cycles_out.exceptions(std::ios::failbit | std::ios::badbit);
    cycles_out.open(output_dir / "cycles.ndjson");

    LifecycleResult res;
    while (solver.step_cycle(cfg)) {
        if (stop && stop()) break;
        const auto& rec = solver.history().back();
        res.cycles_completed = static_cast<std::uint64_t>(rec.cycle);
        res.peak_cycle_temperature_k = std::max(res.peak_cycle_temperature_k, double(rec.t_max_c) + 273.15);
        cycles_out << json({{"cycle", rec.cycle},
                            {"min_soh", double(rec.min_soh_pct) * 0.01},
                            {"max_temperature_k", double(rec.t_max_c) + 273.15},
                            {"max_short_hazard_ratio", double(rec.max_short_hazard_ratio)},
                            {"loss_sei_pct", double(rec.loss_sei_pct)},
                            {"loss_plating_pct", double(rec.loss_plating_pct)},
                            {"loss_electrolyte_pct", double(rec.loss_electrolyte_pct)},
                            {"loss_lam_pct", double(rec.loss_lam_pct)},
                            {"max_busbar_ox_mohm", double(rec.max_busbar_ox_mohm)},
                            {"fluid_health_pct", double(rec.fluid_health_pct)},
                            {"fluid_bdv_kv", double(rec.fluid_bdv_kv)},
                            {"triggered", rec.runaway_triggered}})
                          .dump()
                   << '\n';
        if (rec.runaway_triggered) break;
    }
    cycles_out.close();

    if (solver.runaway_triggered()) {
        res.triggered = true;
        res.triggered_at_cycle = static_cast<std::uint64_t>(solver.trigger_cycle());
        const int idx = solver.trigger_cell_index();
        if (idx >= 0 && idx < int(solver.cells().size()))
            res.trigger_cell_index = static_cast<std::size_t>(solver.cells()[idx].scenario_index);
        res.trigger_cell_id = solver.trigger_cell_id();
        res.trigger_reason = solver.trigger_reason();

        for (const auto& st : solver.cells()) {
            auto& c = scenario.cells[st.scenario_index];
            c.initial_temperature_k = std::max(c.initial_temperature_k, st.temp_k);
            c.initial_temperature_field_k.clear();
            for (auto& panel : scenario.cells) {
                if (!panel.is_battery && panel.shell_contents_id == c.id) {
                    panel.initial_temperature_k = std::max(panel.initial_temperature_k, c.initial_temperature_k);
                    panel.initial_temperature_field_k.clear();
                }
            }
            for (auto& g : scenario.gas_compartments) {
                if (g.owner_cell == st.scenario_index || g.thermal_cell == st.scenario_index)
                    g.initial_temperature_k = c.initial_temperature_k;
            }
            if (c.conversion.enabled) {
                const double max_precursor = std::max(0., 1. - c.conversion.initial_charged_fraction);
                c.conversion.initial_precursor_fraction =
                    std::min(max_precursor, std::max(c.conversion.initial_precursor_fraction, st.d1));
            }
        }
    }
    return res;
}

} // namespace battery::job::detail
