// Layer 5 (Worker Job Adapter): Accelerated electrochemical/thermal lifecycle
// cycling phase delegating to the unified native battery::LifecycleSolver.
// Supports both single-pack cycling and multi-pack manufacturing-spread ensembles.

#include "runner_internal.hpp"
#include "battery_native/contracts/enclosure_medium.hpp"
#include "battery_native/lifecycle/lifecycle_solver.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <numeric>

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

double round_dec(double v, double scale) {
    return std::round(v * scale) / scale;
}

double percentile_sorted(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) return 0.0;
    const double idx = std::clamp(p, 0.0, 1.0) * double(sorted.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
    const std::size_t hi = std::min(sorted.size() - 1, lo + 1);
    const double f = idx - double(lo);
    return sorted[lo] * (1.0 - f) + sorted[hi] * f;
}

nlohmann::json serialize_cycle_record(const LifecycleCycleRecord& rec, double fec_val,
                                      const std::vector<std::string>& cell_ids, bool include_cell_ids) {
    using nlohmann::json;
    json temps = json::array();
    json sohs = json::array();
    json rmohms = json::array();
    json hazards = json::array();
    for (float t : rec.cell_temps_c) temps.push_back(round_dec(double(t), 100.0));
    for (float s : rec.cell_soh) sohs.push_back(round_dec(double(s), 100.0));
    for (float r : rec.cell_r_ohm) rmohms.push_back(round_dec(double(r) * 1000.0, 1000.0));
    for (float h : rec.cell_hazard_ratio) hazards.push_back(round_dec(double(h), 10000.0));

    json j = {{"cycle", rec.cycle},
              {"cum_fec", round_dec(fec_val, 100.0)},
              {"min_soh", round_dec(double(rec.min_soh_pct) * 0.01, 100000.0)},
              {"max_temperature_k", round_dec(double(rec.t_max_c) + 273.15, 100.0)},
              {"mean_temperature_k", round_dec(double(rec.t_mean_c) + 273.15, 100.0)},
              {"fluid_in_temperature_k", round_dec(double(rec.t_fluid_in_c) + 273.15, 100.0)},
              {"fluid_out_temperature_k", round_dec(double(rec.t_fluid_out_c) + 273.15, 100.0)},
              {"i_charge_a", round_dec(double(rec.i_charge_a), 100.0)},
              {"derating_pct", round_dec(double(rec.derating_pct), 10.0)},
              {"r_ratio", round_dec(double(rec.max_r_ratio), 1000.0)},
              {"max_short_hazard_ratio", round_dec(double(rec.max_short_hazard_ratio), 10000.0)},
              {"loss_sei_pct", round_dec(double(rec.loss_sei_pct), 1000.0)},
              {"loss_plating_pct", round_dec(double(rec.loss_plating_pct), 1000.0)},
              {"loss_electrolyte_pct", round_dec(double(rec.loss_electrolyte_pct), 1000.0)},
              {"loss_lam_pct", round_dec(double(rec.loss_lam_pct), 1000.0)},
              {"max_busbar_ox_mohm", round_dec(double(rec.max_busbar_ox_mohm), 10000.0)},
              {"fluid_is_liquid", rec.fluid_is_liquid},
              {"fluid_health_pct", round_dec(double(rec.fluid_health_pct), 100.0)},
              {"fluid_bdv_kv", round_dec(double(rec.fluid_bdv_kv), 100.0)},
              {"hottest_cell", rec.hottest_cell},
              {"cell_temps_c", std::move(temps)},
              {"cell_soh", std::move(sohs)},
              {"cell_r_mohm", std::move(rmohms)},
              {"cell_hazard_ratio", std::move(hazards)},
              {"triggered", rec.runaway_triggered}};
    if (include_cell_ids)
        j["cell_ids"] = cell_ids;
    return j;
}

LifecycleSolverConfig build_solver_config(LifecycleSolver& solver, const Scenario& scenario,
                                          const nlohmann::json& scenario_json, const std::string& mode,
                                          const LifecycleConfig& lc) {
    LifecycleSolverConfig cfg;
    solver.bind_scenario(scenario, cfg);

    cfg.max_cycles = static_cast<int>(std::min<std::uint64_t>(lc.max_cycles, 1000000ULL));
    if (lc.charge_current_a > 0.) cfg.charge_current_a = float(lc.charge_current_a);
    if (lc.discharge_current_a > 0.) cfg.discharge_current_a = float(lc.discharge_current_a);
    else cfg.discharge_current_a = cfg.charge_current_a;
    cfg.station_power_kw = float(std::max(0., lc.station_power_kw));
    cfg.initial_aging_pct = float(std::clamp(lc.initial_aging_pct, 0., 50.));

    const double cell_ah = std::max(0.1, solver.cell_capacity_ah());
    if (lc.charge_window_min > 0. || lc.discharge_rest_min > 0.) {
        cfg.charge_window_min =
            lc.charge_window_min > 0. ? float(std::clamp(lc.charge_window_min, 1.0, 600.0)) : 30.f;
        cfg.discharge_rest_min =
            lc.discharge_rest_min > 0. ? float(std::clamp(lc.discharge_rest_min, 1.0, 600.0)) : 60.f;
    } else if (lc.dod_fraction > 0.) {
        const double i_chg = std::max(0.5, double(cfg.charge_current_a));
        const double i_dis = std::max(0.5, double(cfg.discharge_current_a));
        cfg.charge_window_min = float(std::clamp((lc.dod_fraction * cell_ah / i_chg) * 60.0, 2.0, 600.0));
        cfg.discharge_rest_min = float(std::clamp((lc.dod_fraction * cell_ah / i_dis) * 120.0, 4.0, 600.0));
    } else {
        const double half_cycle_min = std::max(1.0, (0.5 * lc.cycle_duration_s) / 60.0);
        cfg.charge_window_min = float(half_cycle_min);
        cfg.discharge_rest_min = float(half_cycle_min);
    }

    const bool has_custom_curve = !lc.derating_curve.empty();
    const bool enable_bms = (lc.bms_preset != "off") || lc.cold_ramp_enabled || has_custom_curve;
    cfg.bms_derating_enabled = enable_bms;
    cfg.sensor_mode = lc.bms_sensor_mode == "pack_mean"   ? BmsSensorMode::PackMean
                    : lc.bms_sensor_mode == "inlet_cell"  ? BmsSensorMode::InletCell
                    : lc.bms_sensor_mode == "outlet_cell" ? BmsSensorMode::OutletCell
                                                          : BmsSensorMode::Hotspot;
    cfg.bms_cutoff_c = float(lc.bms_cutoff_c);
    cfg.bms_resume_c = float(std::min(lc.bms_resume_c, lc.bms_cutoff_c));
    if (enable_bms) {
        if (has_custom_curve) {
            cfg.derating_curve.clear();
            cfg.derating_curve.reserve(lc.derating_curve.size());
            for (const auto& [t_c, frac] : lc.derating_curve)
                cfg.derating_curve.push_back({float(t_c), float(std::clamp(frac, 0., 1.))});
        } else {
            const std::string eff_preset =
                (lc.bms_preset == "off" || lc.bms_preset == "custom") ? "flat_60c" : lc.bms_preset;
            cfg.derating_curve = build_bms_curve(eff_preset, lc.cold_ramp_enabled);
        }
    }
    cfg.busbar_fault_enabled = lc.busbar_fault_enabled;
    if (lc.busbar_fault_cell >= 0)
        cfg.busbar_fault_cell = lc.busbar_fault_cell;
    cfg.busbar_fault_mohm = float(lc.busbar_fault_mohm);
    cfg.capacity_spread_pct = float(lc.capacity_spread_pct);
    cfg.dcir_spread_pct = float(lc.dcir_spread_pct);
    cfg.cooling_spread_pct = float(lc.cooling_spread_pct);
    cfg.busbar_fault_prob = float(lc.busbar_fault_prob);
    cfg.stop_on_runaway = lc.stop_on_runaway_set ? lc.stop_on_runaway : (mode != "lifecycle_only");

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

    // Apply optional external cold plate contract stored in experiment metadata
    {
        const auto& exp_doc = (scenario_json.contains("experiment") && scenario_json.at("experiment").is_object())
                                  ? scenario_json.at("experiment")
                                  : scenario_json;
        const auto meta = exp_doc.value("metadata", nlohmann::json::object());
        if (meta.contains("external_cooling") && meta.at("external_cooling").is_object()) {
            const auto& cp = meta.at("external_cooling");
            if (cp.value("enabled", false)) {
                const double h_eff = std::clamp(cp.value("h_eff_w_m2k", 1200.0), 10.0, 20000.0);
                const double tim_m = std::clamp(cp.value("tim_thickness_mm", 1.5), 0.0, 20.0) * 1e-3;
                const double tim_k = std::clamp(cp.value("tim_k_w_mk", 2.0), 0.05, 50.0);
                const double plate_m = std::clamp(cp.value("plate_thickness_mm", 8.0), 1.0, 40.0) * 1e-3;
                const double r_series = (tim_m / tim_k) + (plate_m / 167.0) + (1.0 / h_eff);
                cfg.cold_plate_enabled = true;
                cfg.cold_plate_mount = cp.value("mount", std::string("bottom"));
                cfg.cold_plate_temp_c = float(std::clamp(cp.value("coolant_temp_c", 25.0), -30.0, 80.0));
                cfg.cold_plate_h_comb_w_m2k = float(1.0 / std::max(1e-6, r_series));
                cfg.cold_plate_charge_only =
                    cp.value("charge_only", false) || cp.value("schedule", std::string("always")) == "charge_only";
            }
        }
    }

    double max_init_age = 0.;
    for (const auto& c : scenario.cells)
        if (c.is_battery)
            max_init_age = std::max(max_init_age, std::clamp(c.initial_damage + c.aging_fraction, 0., 0.5));
    cfg.initial_aging_pct = float(std::max<double>(cfg.initial_aging_pct, max_init_age * 100.0));
    return cfg;
}

LifecycleResult execute_single_trace(LifecycleSolver& solver, const Scenario& scenario,
                                     const LifecycleSolverConfig& cfg, std::uint64_t seed_nonce,
                                     int max_output_points, nlohmann::json* out_records,
                                     std::ofstream* out_ndjson, const std::function<bool()>& stop) {
    solver.set_seed_nonce(seed_nonce);
    solver.reset(scenario, cfg);

    const double cell_ah = std::max(0.1, solver.cell_capacity_ah());
    const int write_stride = std::max(1, cfg.max_cycles / std::max(1, max_output_points));
    double cum_fec = 0.0;
    LifecycleResult res;
    int last_written_cycle = 0;
    bool wrote_first = false;

    auto emit_record = [&](const LifecycleCycleRecord& rec, double fec_val) {
        const auto j = serialize_cycle_record(rec, fec_val, solver.cell_ids(), !wrote_first);
        wrote_first = true;
        if (out_ndjson)
            (*out_ndjson) << j.dump() << '\n';
        if (out_records)
            out_records->push_back(j);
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

    if (solver.runaway_triggered()) {
        res.triggered = true;
        res.triggered_at_cycle = static_cast<std::uint64_t>(solver.trigger_cycle());
        const int idx = solver.trigger_cell_index();
        if (idx >= 0 && idx < int(solver.cells().size()))
            res.trigger_cell_index = static_cast<std::size_t>(solver.cells()[idx].scenario_index);
        res.trigger_cell_id = solver.trigger_cell_id();
        res.trigger_reason = solver.trigger_reason();
    }
    return res;
}

} // namespace

LifecycleResult run_lifecycle_phase(Scenario& scenario, const nlohmann::json& scenario_json,
                                    const std::string& mode, const LifecycleConfig& lc,
                                    const std::filesystem::path& output_dir,
                                    const std::function<bool()>& stop) {
    using nlohmann::json;

    LifecycleSolver solver;
    LifecycleSolverConfig cfg = build_solver_config(solver, scenario, scenario_json, mode, lc);

    // --- Single-pack path ---
    if (lc.ensemble_runs <= 1) {
        std::ofstream cycles_out;
        cycles_out.exceptions(std::ios::failbit | std::ios::badbit);
        cycles_out.open(output_dir / "cycles.ndjson");
        LifecycleResult res = execute_single_trace(solver, scenario, cfg, lc.seed, 1000, nullptr, &cycles_out, stop);
        cycles_out.close();
        if (res.triggered)
            solver.apply_state_to_scenario(scenario, lc.open_contactor_on_3d);
        return res;
    }

    // --- Batch Manufacturing-Spread Ensemble path (N packs) ---
    const int n_runs = static_cast<int>(std::clamp<std::uint64_t>(lc.ensemble_runs, 2ULL, 200ULL));
    const std::uint64_t base_seed = lc.seed != 0 ? lc.seed : 42ULL;

    // Build shared cycle sample grid for P5/P50/P95 envelopes
    const int band_stride = std::max(1, cfg.max_cycles / 180);
    std::vector<int> band_cycles;
    for (int c = 1; c <= cfg.max_cycles; c += band_stride)
        band_cycles.push_back(c);
    if (band_cycles.empty() || band_cycles.back() != cfg.max_cycles)
        band_cycles.push_back(cfg.max_cycles);
    const std::size_t n_bands = band_cycles.size();

    std::vector<std::vector<double>> band_soh(n_bands);
    std::vector<std::vector<double>> band_tmax(n_bands);
    std::vector<int> band_isc_count(n_bands, 0);
    std::vector<int> band_runaway_count(n_bands, 0);
    for (std::size_t b = 0; b < n_bands; ++b) {
        band_soh[b].reserve(n_runs);
        band_tmax[b].reserve(n_runs);
    }

    struct RunSummary {
        int run_index = 0;
        std::uint64_t seed = 0;
        int cycles_completed = 0;
        int eol80_cycle = -1;
        double final_soh_pct = 100.0;
        double peak_temp_c = 25.0;
        int isc_cycle = -1;
        int runaway_cycle = -1;
        std::string trigger_cell_id;
        std::string trigger_reason;
        std::string hottest_cell_id;
        std::string weakest_cell_id;
    };
    std::vector<RunSummary> runs;
    runs.reserve(n_runs);

    struct CellHotspotAccum {
        std::string id;
        int weakest_count = 0;
        int hottest_count = 0;
        int isc_count = 0;
        int runaway_count = 0;
        double sum_final_soh = 0.0;
        double min_final_soh = 100.0;
        double sum_peak_temp = 0.0;
    };
    std::vector<CellHotspotAccum> hotspots;
    bool hotspots_init = false;
    std::vector<json> all_pack_traces;
    all_pack_traces.reserve(static_cast<std::size_t>(n_runs));
    const std::size_t per_pack_cap = (n_runs <= 25) ? 80 : 48;

    // For batch spread, detect runaway even in lifecycle_only if stop_on_runaway was not explicitly disabled,
    // so users can see the exact fleet runaway probability.
    LifecycleSolverConfig ens_cfg = cfg;
    if (!lc.stop_on_runaway_set)
        ens_cfg.stop_on_runaway = true;

    for (int r = 0; r < n_runs; ++r) {
        if (stop && stop()) break;
        const std::uint64_t run_seed = base_seed + static_cast<std::uint64_t>(r) * 0x9E3779B97F4A7C15ULL;
        solver.set_seed_nonce(run_seed);
        solver.reset(scenario, ens_cfg);

        const auto& cids = solver.cell_ids();
        if (!hotspots_init) {
            hotspots.resize(cids.size());
            for (std::size_t ci = 0; ci < cids.size(); ++ci)
                hotspots[ci].id = cids[ci];
            hotspots_init = true;
        }
        std::vector<double> cell_peak_t(cids.size(), -1e9);

        RunSummary rs;
        rs.run_index = r;
        rs.seed = run_seed;
        std::size_t b_ptr = 0;
        int isc_cell_idx = -1;

        while (solver.step_cycle(ens_cfg)) {
            const auto& rec = solver.history().back();
            rs.cycles_completed = rec.cycle;
            rs.final_soh_pct = double(rec.min_soh_pct);
            if (double(rec.t_max_c) > rs.peak_temp_c) {
                rs.peak_temp_c = double(rec.t_max_c);
                if (rec.hottest_cell >= 0 && rec.hottest_cell < int(cids.size()))
                    rs.hottest_cell_id = cids[rec.hottest_cell];
            }
            for (std::size_t ci = 0; ci < rec.cell_temps_c.size() && ci < cell_peak_t.size(); ++ci)
                cell_peak_t[ci] = std::max(cell_peak_t[ci], double(rec.cell_temps_c[ci]));

            if (rs.eol80_cycle < 0 && rec.min_soh_pct <= 80.0f)
                rs.eol80_cycle = rec.cycle;
            if (rs.isc_cycle < 0 && rec.max_short_hazard_ratio >= 1.0f) {
                rs.isc_cycle = rec.cycle;
                // Find highest-hazard / weakest cell at ISC onset
                double worst_s = 1e9;
                for (std::size_t ci = 0; ci < rec.cell_soh.size(); ++ci) {
                    if (double(rec.cell_soh[ci]) < worst_s) {
                        worst_s = double(rec.cell_soh[ci]);
                        isc_cell_idx = static_cast<int>(ci);
                    }
                }
            }
            while (b_ptr < n_bands && band_cycles[b_ptr] <= rec.cycle) {
                band_soh[b_ptr].push_back(double(rec.min_soh_pct));
                band_tmax[b_ptr].push_back(double(rec.t_max_c));
                if (rs.isc_cycle > 0 && rs.isc_cycle <= band_cycles[b_ptr])
                    band_isc_count[b_ptr]++;
                if (rec.runaway_triggered)
                    band_runaway_count[b_ptr]++;
                ++b_ptr;
            }
            if (rec.runaway_triggered) {
                rs.runaway_cycle = rec.cycle;
                rs.trigger_cell_id = solver.trigger_cell_id();
                rs.trigger_reason = solver.trigger_reason();
                break;
            }
        }

        // Fill remaining band checkpoints after early runaway termination
        while (b_ptr < n_bands) {
            band_soh[b_ptr].push_back(rs.final_soh_pct);
            band_tmax[b_ptr].push_back(rs.peak_temp_c);
            if (rs.isc_cycle > 0) band_isc_count[b_ptr]++;
            if (rs.runaway_cycle > 0) band_runaway_count[b_ptr]++;
            ++b_ptr;
        }

        // Update per-cell hotspot statistics
        if (!solver.history().empty()) {
            const auto& last = solver.history().back();
            int weakest_idx = 0;
            double weakest_soh = 1e9;
            int hottest_idx = 0;
            double hottest_t = -1e9;
            for (std::size_t ci = 0; ci < hotspots.size(); ++ci) {
                const double s = ci < last.cell_soh.size() ? double(last.cell_soh[ci]) : rs.final_soh_pct;
                hotspots[ci].sum_final_soh += s;
                hotspots[ci].min_final_soh = std::min(hotspots[ci].min_final_soh, s);
                hotspots[ci].sum_peak_temp += cell_peak_t[ci];
                if (s < weakest_soh) {
                    weakest_soh = s;
                    weakest_idx = static_cast<int>(ci);
                }
                if (cell_peak_t[ci] > hottest_t) {
                    hottest_t = cell_peak_t[ci];
                    hottest_idx = static_cast<int>(ci);
                }
            }
            if (weakest_idx < int(hotspots.size())) {
                hotspots[weakest_idx].weakest_count++;
                rs.weakest_cell_id = hotspots[weakest_idx].id;
            }
            if (hottest_idx < int(hotspots.size()))
                hotspots[hottest_idx].hottest_count++;
            if (isc_cell_idx >= 0 && isc_cell_idx < int(hotspots.size()))
                hotspots[isc_cell_idx].isc_count++;
            if (rs.runaway_cycle > 0) {
                const int ti = solver.trigger_cell_index();
                if (ti >= 0 && ti < int(hotspots.size()))
                    hotspots[ti].runaway_count++;
            }
        }
        // Capture compact decimated trace for per-pack inspection in UI (zero extra solver work)
        json trace_arr = json::array();
        const auto& hist = solver.history();
        if (!hist.empty()) {
            const std::size_t step_stride = std::max<std::size_t>(1, hist.size() / per_pack_cap);
            const double cell_ah_ens = std::max(0.1, solver.cell_capacity_ah());
            double fec_acc = 0.0;
            for (std::size_t hi = 0; hi < hist.size(); ++hi) {
                const auto& hrec = hist[hi];
                fec_acc += (double(hrec.i_charge_a) * (double(ens_cfg.charge_window_min) / 60.0)) / cell_ah_ens;
                const bool keep = (hi == 0) || (hi + 1 == hist.size()) || (hi % step_stride == 0) || hrec.runaway_triggered;
                if (keep) {
                    trace_arr.push_back(serialize_cycle_record(hrec, fec_acc, cids, trace_arr.empty()));
                }
            }
        }
        all_pack_traces.push_back(std::move(trace_arr));
        runs.push_back(std::move(rs));
    }

    if (runs.empty()) {
        std::ofstream empty_out(output_dir / "cycles.ndjson");
        return {};
    }

    const int completed_runs = static_cast<int>(runs.size());
    std::vector<int> order_by_soh(completed_runs);
    std::iota(order_by_soh.begin(), order_by_soh.end(), 0);
    std::sort(order_by_soh.begin(), order_by_soh.end(), [&](int a, int b) {
        if (std::abs(runs[a].final_soh_pct - runs[b].final_soh_pct) > 1e-6)
            return runs[a].final_soh_pct < runs[b].final_soh_pct;
        return runs[a].cycles_completed < runs[b].cycles_completed;
    });

    const int worst_idx = order_by_soh.front();
    const int median_idx = order_by_soh[completed_runs / 2];
    int earliest_runaway_idx = -1;
    for (int i = 0; i < completed_runs; ++i) {
        if (runs[i].runaway_cycle > 0) {
            if (earliest_runaway_idx < 0 || runs[i].runaway_cycle < runs[earliest_runaway_idx].runaway_cycle)
                earliest_runaway_idx = i;
        }
    }
    int earliest_isc_idx = -1;
    for (int i = 0; i < completed_runs; ++i) {
        if (runs[i].isc_cycle > 0) {
            if (earliest_isc_idx < 0 || runs[i].isc_cycle < runs[earliest_isc_idx].isc_cycle)
                earliest_isc_idx = i;
        }
    }
    const int earliest_event_idx = earliest_runaway_idx >= 0 ? earliest_runaway_idx : earliest_isc_idx;

    // Emit full representative traces: median -> cycles.ndjson; worst & earliest_event -> ensemble.json
    std::ofstream cycles_out;
    cycles_out.exceptions(std::ios::failbit | std::ios::badbit);
    cycles_out.open(output_dir / "cycles.ndjson");
    LifecycleResult median_res =
        execute_single_trace(solver, scenario, ens_cfg, runs[median_idx].seed, 600, nullptr, &cycles_out, stop);
    cycles_out.close();

    json worst_records = json::array();
    execute_single_trace(solver, scenario, ens_cfg, runs[worst_idx].seed, 300, &worst_records, nullptr, stop);

    json earliest_records = json::array();
    LifecycleResult runaway_res;
    if (earliest_event_idx >= 0) {
        runaway_res = execute_single_trace(solver, scenario, ens_cfg, runs[earliest_event_idx].seed, 300,
                                           &earliest_records, nullptr, stop);
        if (mode == "mixed_lifecycle_to_3d" && runaway_res.triggered) {
            solver.apply_state_to_scenario(scenario, lc.open_contactor_on_3d);
        }
    }

    // Aggregate statistics
    int safe_count = 0, isc_count = 0, runaway_count = 0;
    std::vector<double> final_sohs, peak_temps, eol80_vals;
    for (const auto& rs : runs) {
        final_sohs.push_back(rs.final_soh_pct);
        peak_temps.push_back(rs.peak_temp_c);
        if (rs.eol80_cycle > 0) eol80_vals.push_back(double(rs.eol80_cycle));
        if (rs.runaway_cycle > 0) runaway_count++;
        else if (rs.isc_cycle > 0) isc_count++;
        else safe_count++;
    }
    std::sort(final_sohs.begin(), final_sohs.end());
    std::sort(peak_temps.begin(), peak_temps.end());
    std::sort(eol80_vals.begin(), eol80_vals.end());

    // Compute normalized per-cell hotspot score in [0..1]
    double max_raw_score = 0.0;
    std::vector<double> raw_scores(hotspots.size(), 0.0);
    for (std::size_t ci = 0; ci < hotspots.size(); ++ci) {
        const auto& h = hotspots[ci];
        raw_scores[ci] = 4.0 * double(h.runaway_count) + 2.5 * double(h.isc_count) +
                         1.5 * double(h.weakest_count) + 1.0 * double(h.hottest_count);
        max_raw_score = std::max(max_raw_score, raw_scores[ci]);
    }
    std::string top_culprit_id;
    double best_score = -1.0;
    json cell_hotspots_json = json::array();
    for (std::size_t ci = 0; ci < hotspots.size(); ++ci) {
        const auto& h = hotspots[ci];
        const double score = max_raw_score > 1e-9 ? (raw_scores[ci] / max_raw_score) : 0.0;
        if (raw_scores[ci] > best_score) {
            best_score = raw_scores[ci];
            top_culprit_id = h.id;
        }
        cell_hotspots_json.push_back(
            {{"id", h.id},
             {"weakest_count", h.weakest_count},
             {"hottest_count", h.hottest_count},
             {"isc_count", h.isc_count},
             {"runaway_count", h.runaway_count},
             {"weakest_pct", round_dec(100.0 * double(h.weakest_count) / double(completed_runs), 10.0)},
             {"hottest_pct", round_dec(100.0 * double(h.hottest_count) / double(completed_runs), 10.0)},
             {"runaway_pct", round_dec(100.0 * double(h.runaway_count) / double(completed_runs), 10.0)},
             {"mean_final_soh_pct", round_dec(h.sum_final_soh / double(completed_runs), 100.0)},
             {"min_final_soh_pct", round_dec(h.min_final_soh, 100.0)},
             {"mean_peak_temp_c", round_dec(h.sum_peak_temp / double(completed_runs), 100.0)},
             {"hotspot_score", round_dec(score, 1000.0)}});
    }

    json bands_json = json::array();
    for (std::size_t b = 0; b < n_bands; ++b) {
        auto& svec = band_soh[b];
        auto& tvec = band_tmax[b];
        std::sort(svec.begin(), svec.end());
        std::sort(tvec.begin(), tvec.end());
        bands_json.push_back(
            {{"cycle", band_cycles[b]},
             {"soh_p5", round_dec(percentile_sorted(svec, 0.05), 100.0)},
             {"soh_p50", round_dec(percentile_sorted(svec, 0.50), 100.0)},
             {"soh_p95", round_dec(percentile_sorted(svec, 0.95), 100.0)},
             {"t_max_p5_c", round_dec(percentile_sorted(tvec, 0.05), 100.0)},
             {"t_max_p50_c", round_dec(percentile_sorted(tvec, 0.50), 100.0)},
             {"t_max_p95_c", round_dec(percentile_sorted(tvec, 0.95), 100.0)},
             {"isc_cum_pct", round_dec(100.0 * double(band_isc_count[b]) / double(completed_runs), 10.0)},
             {"runaway_cum_pct", round_dec(100.0 * double(band_runaway_count[b]) / double(completed_runs), 10.0)}});
    }

    json runs_table = json::array();
    for (const auto& rs : runs) {
        runs_table.push_back(
            {{"run_index", rs.run_index},
             {"seed", rs.seed},
             {"cycles_completed", rs.cycles_completed},
             {"eol80_cycle", rs.eol80_cycle > 0 ? json(rs.eol80_cycle) : json(nullptr)},
             {"final_soh_pct", round_dec(rs.final_soh_pct, 100.0)},
             {"peak_temp_c", round_dec(rs.peak_temp_c, 100.0)},
             {"isc_cycle", rs.isc_cycle > 0 ? json(rs.isc_cycle) : json(nullptr)},
             {"runaway_cycle", rs.runaway_cycle > 0 ? json(rs.runaway_cycle) : json(nullptr)},
             {"trigger_cell_id", rs.trigger_cell_id},
             {"hottest_cell_id", rs.hottest_cell_id},
             {"weakest_cell_id", rs.weakest_cell_id},
             {"outcome", rs.runaway_cycle > 0 ? "runaway" : (rs.isc_cycle > 0 ? "isc_hazard" : "safe")}});
    }

    json summary_json = {
        {"runs", completed_runs},
        {"safe_count", safe_count},
        {"isc_count", isc_count},
        {"runaway_count", runaway_count},
        {"safe_pct", round_dec(100.0 * double(safe_count) / double(completed_runs), 10.0)},
        {"isc_pct", round_dec(100.0 * double(isc_count) / double(completed_runs), 10.0)},
        {"runaway_pct", round_dec(100.0 * double(runaway_count) / double(completed_runs), 10.0)},
        {"final_soh_p5", round_dec(percentile_sorted(final_sohs, 0.05), 100.0)},
        {"final_soh_p50", round_dec(percentile_sorted(final_sohs, 0.50), 100.0)},
        {"final_soh_p95", round_dec(percentile_sorted(final_sohs, 0.95), 100.0)},
        {"peak_temp_p50_c", round_dec(percentile_sorted(peak_temps, 0.50), 100.0)},
        {"peak_temp_p95_c", round_dec(percentile_sorted(peak_temps, 0.95), 100.0)},
        {"eol80_reached_count", static_cast<int>(eol80_vals.size())},
        {"eol80_p5", eol80_vals.empty() ? json(nullptr) : json(int(std::round(percentile_sorted(eol80_vals, 0.05))))},
        {"eol80_p50", eol80_vals.empty() ? json(nullptr) : json(int(std::round(percentile_sorted(eol80_vals, 0.50))))},
        {"eol80_p95", eol80_vals.empty() ? json(nullptr) : json(int(std::round(percentile_sorted(eol80_vals, 0.95))))},
        {"earliest_runaway_cycle",
         earliest_runaway_idx >= 0 ? json(runs[earliest_runaway_idx].runaway_cycle) : json(nullptr)},
        {"earliest_isc_cycle", earliest_isc_idx >= 0 ? json(runs[earliest_isc_idx].isc_cycle) : json(nullptr)},
        {"top_culprit_cell_id", top_culprit_id},
        {"median_run_index", median_idx},
        {"worst_soh_run_index", worst_idx},
        {"earliest_event_run_index", earliest_event_idx >= 0 ? json(earliest_event_idx) : json(nullptr)},
    };

    // Select which individual pack traces to include in ensemble.json (all packs up to 50;
    // for larger batches up to 200, include 40 quantile-spaced packs + all runaway/ISC packs).
    json pack_traces_obj = json::object();
    std::vector<int> trace_indices;
    if (completed_runs <= 50) {
        trace_indices = order_by_soh;
    } else {
        std::vector<bool> picked(static_cast<std::size_t>(completed_runs), false);
        const int target_q = 40;
        for (int q = 0; q < target_q; ++q) {
            const int pos = (q * (completed_runs - 1)) / (target_q - 1);
            picked[static_cast<std::size_t>(order_by_soh[static_cast<std::size_t>(pos)])] = true;
        }
        picked[static_cast<std::size_t>(worst_idx)] = true;
        picked[static_cast<std::size_t>(median_idx)] = true;
        if (earliest_event_idx >= 0) picked[static_cast<std::size_t>(earliest_event_idx)] = true;
        for (int i = 0; i < completed_runs; ++i) {
            if (runs[static_cast<std::size_t>(i)].runaway_cycle > 0 || runs[static_cast<std::size_t>(i)].isc_cycle > 0)
                picked[static_cast<std::size_t>(i)] = true;
        }
        for (int i : order_by_soh) {
            if (picked[static_cast<std::size_t>(i)]) trace_indices.push_back(i);
        }
    }
    for (int idx : trace_indices) {
        if (idx >= 0 && idx < int(all_pack_traces.size()))
            pack_traces_obj[std::to_string(idx)] = std::move(all_pack_traces[static_cast<std::size_t>(idx)]);
    }

    json ensemble_doc = {
        {"schema_version", 1},
        {"spread",
         {{"ensemble_runs", completed_runs},
          {"capacity_spread_pct", lc.capacity_spread_pct},
          {"dcir_spread_pct", lc.dcir_spread_pct},
          {"cooling_spread_pct", lc.cooling_spread_pct},
          {"busbar_fault_prob", lc.busbar_fault_prob},
          {"busbar_fault_mohm", lc.busbar_fault_mohm},
          {"base_seed", base_seed}}},
        {"summary", summary_json},
        {"bands", std::move(bands_json)},
        {"cell_hotspots", std::move(cell_hotspots_json)},
        {"runs", std::move(runs_table)},
        {"pack_traces", std::move(pack_traces_obj)},
        {"worst_soh_cycles", std::move(worst_records)},
        {"earliest_event_cycles", std::move(earliest_records)},
    };

    {
        std::ofstream ens_out;
        ens_out.exceptions(std::ios::failbit | std::ios::badbit);
        ens_out.open(output_dir / "ensemble.json");
        ens_out << ensemble_doc.dump();
        ens_out.close();
    }

    LifecycleResult final_res = (mode == "mixed_lifecycle_to_3d" && runaway_res.triggered) ? runaway_res : median_res;
    final_res.peak_cycle_temperature_k =
        std::max(final_res.peak_cycle_temperature_k, 273.15 + percentile_sorted(peak_temps, 0.95));
    final_res.has_ensemble = true;
    final_res.ensemble_summary = std::move(summary_json);
    return final_res;
}

} // namespace battery::job::detail
