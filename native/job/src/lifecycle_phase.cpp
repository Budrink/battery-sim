// Layer 5 (Worker Job Adapter): Accelerated electrochemical/thermal lifecycle
// cycling phase delegating to the unified native battery::LifecycleSolver.

#include "runner_internal.hpp"
#include "battery_native/contracts/enclosure_medium.hpp"
#include "battery_native/lifecycle/lifecycle_solver.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>

namespace battery::job::detail {
namespace {

std::vector<DeratingPoint> build_bms_curve(const std::string& preset, bool cold_ramp) {
    std::vector<DeratingPoint> pts;
    if (cold_ramp) {
        pts.push_back({-5.f, 0.15f});
        pts.push_back({0.f, 0.25f});
        pts.push_back({10.f, 1.00f});
    } else {
        pts.push_back({-20.f, 1.00f});
    }
    if (preset == "conservative_35c") {
        pts.push_back({35.f, 1.00f});
        pts.push_back({43.f, 0.65f});
        pts.push_back({50.f, 0.35f});
        pts.push_back({56.f, 0.15f});
        pts.push_back({60.f, 0.00f});
    } else if (preset == "moderate_42c") {
        pts.push_back({42.f, 1.00f});
        pts.push_back({50.f, 0.55f});
        pts.push_back({56.f, 0.20f});
        pts.push_back({60.f, 0.00f});
    } else {
        // flat_60c
        pts.push_back({59.9f, 1.00f});
        pts.push_back({60.0f, 0.00f});
    }
    return pts;
}

} // namespace

LifecycleResult run_lifecycle_phase(Scenario& scenario, const nlohmann::json& scenario_json,
                                    const std::string& mode, const LifecycleConfig& lc,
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

    const double cell_ah = std::max(0.1, solver.cell_capacity_ah());
    if (lc.dod_fraction > 0.) {
        const double i_chg = std::max(0.5, double(cfg.charge_current_a));
        const double i_dis = std::max(0.5, double(cfg.discharge_current_a));
        cfg.charge_window_min = float(std::clamp((lc.dod_fraction * cell_ah / i_chg) * 60.0, 2.0, 600.0));
        cfg.discharge_rest_min = float(std::clamp((lc.dod_fraction * cell_ah / i_dis) * 120.0, 4.0, 600.0));
    } else {
        const double half_cycle_min = std::max(1.0, (0.5 * lc.cycle_duration_s) / 60.0);
        cfg.charge_window_min = float(half_cycle_min);
        cfg.discharge_rest_min = float(half_cycle_min);
    }

    // BMS thermal derating configuration
    const bool enable_bms = (lc.bms_preset != "off") || lc.cold_ramp_enabled;
    cfg.bms_derating_enabled = enable_bms;
    cfg.bms_cutoff_c = float(lc.bms_cutoff_c);
    cfg.bms_resume_c = float(lc.bms_resume_c);
    if (enable_bms) {
        cfg.derating_curve = build_bms_curve(lc.bms_preset == "off" ? "flat_60c" : lc.bms_preset,
                                             lc.cold_ramp_enabled);
    }
    cfg.busbar_fault_enabled = false;
    cfg.stop_on_runaway = lc.stop_on_runaway_set ? lc.stop_on_runaway : (mode != "lifecycle_only");

    // Cooling loop: prefer explicit enclosure medium & circulation from contract unless 0D override is requested.
    bool applied_enclosure = false;
    if (lc.use_enclosure_cooling && !(lc.heat_transfer_w_per_k > 0.)) {
        const std::string cid = primary_enclosure_id(scenario_json);
        if (!cid.empty()) {
            const auto flow = analyze_enclosure_flow(scenario_json, cid);
            LifecycleSolver::apply_enclosure_flow(flow, cfg);
            cfg.explicit_cell_conductance_w_k = 0.f;
            applied_enclosure = true;
        }
    }

    if (applied_enclosure) {
        if (lc.ambient_temperature_k > 0.) {
            const float amb_c = float(lc.ambient_temperature_k - 273.15);
            cfg.ambient_temp_c = amb_c;
            if (cfg.loop_type != "active_chiller")
                cfg.inlet_temp_c = amb_c;
        }
    } else {
        double amb_k = lc.ambient_temperature_k;
        if (!(amb_k > 0.)) {
            for (const auto& c : scenario.cells)
                if (c.is_battery) { amb_k = c.initial_temperature_k; break; }
        }
        if (!(amb_k > 0.)) amb_k = 298.15;
        cfg.inlet_temp_c = float(amb_k - 273.15);
        cfg.ambient_temp_c = float(amb_k - 273.15);
        cfg.fluid = FluidPreset::AirOnly;
        cfg.use_custom_medium = false;
        cfg.flow_rate_l_min = 0.f;
        cfg.explicit_cell_conductance_w_k =
            lc.heat_transfer_w_per_k > 0. ? float(lc.heat_transfer_w_per_k) : 0.05f;
    }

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

    const int write_stride = std::max(1, cfg.max_cycles / 2000);
    double cum_fec = 0.0;
    LifecycleResult res;
    int last_written_cycle = 0;

    auto emit_record = [&](const LifecycleCycleRecord& rec, double fec_val) {
        cycles_out << json({{"cycle", rec.cycle},
                            {"cum_fec", fec_val},
                            {"min_soh", double(rec.min_soh_pct) * 0.01},
                            {"max_temperature_k", double(rec.t_max_c) + 273.15},
                            {"mean_temperature_k", double(rec.t_mean_c) + 273.15},
                            {"fluid_out_temperature_k", double(rec.t_fluid_out_c) + 273.15},
                            {"i_charge_a", double(rec.i_charge_a)},
                            {"derating_pct", double(rec.derating_pct)},
                            {"r_ratio", double(rec.max_r_ratio)},
                            {"max_short_hazard_ratio", double(rec.max_short_hazard_ratio)},
                            {"loss_sei_pct", double(rec.loss_sei_pct)},
                            {"loss_plating_pct", double(rec.loss_plating_pct)},
                            {"loss_electrolyte_pct", double(rec.loss_electrolyte_pct)},
                            {"loss_lam_pct", double(rec.loss_lam_pct)},
                            {"max_busbar_ox_mohm", double(rec.max_busbar_ox_mohm)},
                            {"fluid_is_liquid", rec.fluid_is_liquid},
                            {"fluid_health_pct", double(rec.fluid_health_pct)},
                            {"fluid_bdv_kv", double(rec.fluid_bdv_kv)},
                            {"triggered", rec.runaway_triggered}})
                          .dump()
                   << '\n';
        last_written_cycle = rec.cycle;
    };

    while (solver.step_cycle(cfg)) {
        if (stop && stop()) break;
        const auto& rec = solver.history().back();
        cum_fec += (double(rec.i_charge_a) * (double(cfg.charge_window_min) / 60.0)) / cell_ah;
        res.cycles_completed = static_cast<std::uint64_t>(rec.cycle);
        res.peak_cycle_temperature_k = std::max(res.peak_cycle_temperature_k, double(rec.t_max_c) + 273.15);
        res.total_fec = cum_fec;
        res.final_soh = double(rec.min_soh_pct) * 0.01;
        res.final_loss_sei_pct = double(rec.loss_sei_pct);
        res.final_loss_plating_pct = double(rec.loss_plating_pct);
        res.final_loss_electrolyte_pct = double(rec.loss_electrolyte_pct);
        res.final_loss_lam_pct = double(rec.loss_lam_pct);
        res.final_busbar_ox_mohm = double(rec.max_busbar_ox_mohm);
        res.fluid_is_liquid = rec.fluid_is_liquid;
        res.final_fluid_health_pct = double(rec.fluid_health_pct);
        res.final_fluid_bdv_kv = double(rec.fluid_bdv_kv);

        bool milestone = false;
        if (res.eol80_cycle < 0 && rec.min_soh_pct <= 80.0f) {
            res.eol80_cycle = rec.cycle;
            res.eol80_fec = cum_fec;
            milestone = true;
        }
        if (res.isc_hazard_cycle < 0 && rec.max_short_hazard_ratio >= 1.0f) {
            res.isc_hazard_cycle = rec.cycle;
            res.isc_mechanism = (rec.loss_plating_pct > 1.5f && rec.min_soh_pct > 70.0f)
                                    ? "plating_dendrite_isc"
                                    : "post_knee_aging_isc";
            milestone = true;
        }

        if (rec.cycle == 1 || rec.cycle % write_stride == 0 || milestone || rec.runaway_triggered ||
            rec.cycle >= cfg.max_cycles) {
            emit_record(rec, cum_fec);
        }
        if (rec.runaway_triggered) break;
    }

    if (!solver.history().empty() && last_written_cycle != solver.history().back().cycle) {
        emit_record(solver.history().back(), cum_fec);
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
        solver.apply_state_to_scenario(scenario);
    }
    return res;
}

} // namespace battery::job::detail
