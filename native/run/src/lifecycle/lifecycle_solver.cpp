#include "battery_native/lifecycle/lifecycle_solver.hpp"
#include "battery_native/chemistry/conversion.hpp"
#include "battery_native/chemistry/internal_short.hpp"
#include "battery_native/electrical/charge_aging.hpp"
#include "battery_native/electrical/external_aging.hpp"
#include "battery_native/thermal/state_geometry.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>

namespace battery {
namespace {

double eval_table(const ScalarTable& t, double x) {
    if (t.count <= 0) return 0.;
    if (x <= t.temperature_k[0]) return t.value[0];
    if (x >= t.temperature_k[t.count - 1]) return t.value[t.count - 1];
    for (int i = 1; i < t.count; ++i) {
        if (x <= t.temperature_k[i]) {
            const double span = t.temperature_k[i] - t.temperature_k[i - 1];
            const double f = span > 0. ? (x - t.temperature_k[i - 1]) / span : 0.;
            return t.value[i - 1] + f * (t.value[i] - t.value[i - 1]);
        }
    }
    return t.value[t.count - 1];
}

// Integrate table average over [soc_lo, soc_hi] with 8-point midpoint rule.
double mean_soc_table(const ScalarTable& t, double soc_lo, double soc_hi) {
    if (t.count <= 0) return 0.;
    double sum = 0.;
    constexpr int kN = 8;
    for (int i = 0; i < kN; ++i) {
        const double s = soc_lo + (soc_hi - soc_lo) * (double(i) + 0.5) / double(kN);
        sum += eval_table(t, s);
    }
    return sum / double(kN);
}

double cell_wetted_area(const CellConfig& c) {
    if (c.shape == ShapeKind::Cylinder && c.dimensions_m.size() >= 2) {
        const double r = c.dimensions_m[0], h = c.dimensions_m[1];
        return 2. * 3.141592653589793 * r * h + 2. * 3.141592653589793 * r * r;
    }
    if (c.dimensions_m.size() >= 3) {
        const double lx = c.dimensions_m[0], ly = c.dimensions_m[1], lz = c.dimensions_m[2];
        // Two broad faces + two narrow faces + bottom (top carries busbars)
        return 2. * (lx * lz + ly * lz) + lx * ly;
    }
    return 0.06;
}

double cell_volume_m3(const CellConfig& c) {
    if (c.shape == ShapeKind::Cylinder && c.dimensions_m.size() >= 2)
        return 3.141592653589793 * c.dimensions_m[0] * c.dimensions_m[0] * c.dimensions_m[1];
    if (c.dimensions_m.size() >= 3)
        return c.dimensions_m[0] * c.dimensions_m[1] * c.dimensions_m[2];
    return 1e-4;
}

const char* fluid_preset_id(FluidPreset preset) {
    switch (preset) {
        case FluidPreset::SyntheticPAO: return "synthetic_pao";
        case FluidPreset::DielectricEster: return "dielectric_ester";
        case FluidPreset::SiliconeOil: return "silicone_oil";
        case FluidPreset::Fluoroketone: return "fluoroketone";
        case FluidPreset::AirOnly: return "air";
    }
    return "synthetic_pao";
}

CavityMediumSpec resolve_cavity_medium(const LifecycleSolverConfig& cfg) {
    return cfg.use_custom_medium ? cfg.medium_spec : cavity_medium_preset(fluid_preset_id(cfg.fluid));
}

} // namespace

DielectricFluidSpec dielectric_fluid_spec(FluidPreset preset) {
    // Single source of truth: project CavityMediumSpec from enclosure_medium.hpp.
    static const std::string kNames[] = {
        cavity_medium_preset("synthetic_pao").name,
        cavity_medium_preset("dielectric_ester").name,
        cavity_medium_preset("silicone_oil").name,
        cavity_medium_preset("fluoroketone").name,
        cavity_medium_preset("air").name,
    };
    const int idx = std::clamp(static_cast<int>(preset), 0, 4);
    const auto med = cavity_medium_preset(fluid_preset_id(preset));
    return {kNames[idx].c_str(),
            float(med.density_kg_m3),
            float(med.specific_heat_j_kg_k),
            float(med.conductivity_w_m_k),
            float(med.boiling_point_c),
            float(med.h_natural_w_m2_k),
            float(med.h_forced_ref_w_m2_k),
            {med.tint_rgb[0], med.tint_rgb[1], med.tint_rgb[2]}};
}

float LifecycleSolver::evaluate_derating(const std::vector<DeratingPoint>& curve, float temp_c) {
    if (curve.empty()) return 1.f;
    if (curve.size() == 1) return std::clamp(curve.front().current_fraction, 0.f, 1.f);
    if (temp_c <= curve.front().temp_c) return std::clamp(curve.front().current_fraction, 0.f, 1.f);
    if (temp_c >= curve.back().temp_c) return std::clamp(curve.back().current_fraction, 0.f, 1.f);
    for (std::size_t i = 1; i < curve.size(); ++i) {
        if (temp_c <= curve[i].temp_c) {
            const float span = curve[i].temp_c - curve[i - 1].temp_c;
            const float f = span > 1e-5f ? (temp_c - curve[i - 1].temp_c) / span : 0.f;
            const float val = curve[i - 1].current_fraction +
                              f * (curve[i].current_fraction - curve[i - 1].current_fraction);
            return std::clamp(val, 0.f, 1.f);
        }
    }
    return std::clamp(curve.back().current_fraction, 0.f, 1.f);
}

bool LifecycleSolver::load_derating_csv(const std::string& path, std::vector<DeratingPoint>& out, std::string& error) {
    std::ifstream in(path);
    if (!in) {
        error = "Cannot open CSV file: " + path;
        return false;
    }
    std::vector<DeratingPoint> pts;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::replace(line.begin(), line.end(), ';', ',');
        std::stringstream ss(line);
        std::string a, b;
        if (!std::getline(ss, a, ',') || !std::getline(ss, b, ',')) continue;
        try {
            float tc = std::stof(a);
            float frac = std::stof(b);
            if (frac > 1.5f) frac *= 0.01f;
            pts.push_back({std::clamp(tc, -40.f, 150.f), std::clamp(frac, 0.f, 1.f)});
        } catch (...) {
            continue;
        }
    }
    if (pts.size() < 2) {
        error = "CSV must contain at least 2 numeric rows (temp_c,current_fraction)";
        return false;
    }
    std::sort(pts.begin(), pts.end(), [](const auto& x, const auto& y) { return x.temp_c < y.temp_c; });
    out = std::move(pts);
    error.clear();
    return true;
}

bool LifecycleSolver::save_derating_csv(const std::string& path, const std::vector<DeratingPoint>& curve,
                                        std::string& error) {
    std::ofstream out(path);
    if (!out) {
        error = "Cannot write CSV file: " + path;
        return false;
    }
    out << "temp_c,current_fraction\n";
    for (const auto& p : curve)
        out << p.temp_c << ',' << p.current_fraction << '\n';
    error.clear();
    return true;
}

void LifecycleSolver::apply_enclosure_flow(const EnclosureFlowAnalysis& flow, LifecycleSolverConfig& cfg) {
    cfg.use_custom_medium = true;
    cfg.medium_spec = flow.medium;
    if (!flow.medium.is_liquid())
        cfg.fluid = FluidPreset::AirOnly;
    else if (flow.medium.preset == "dielectric_ester")
        cfg.fluid = FluidPreset::DielectricEster;
    else if (flow.medium.preset == "silicone_oil")
        cfg.fluid = FluidPreset::SiliconeOil;
    else if (flow.medium.preset == "fluoroketone")
        cfg.fluid = FluidPreset::Fluoroketone;
    else
        cfg.fluid = FluidPreset::SyntheticPAO;

    cfg.loop_type = flow.circulation.loop_type;
    cfg.flow_rate_l_min = flow.forced_active ? float(flow.effective_flow_l_min) : 0.f;
    cfg.ambient_temp_c = float(flow.circulation.ambient_temperature_k - 273.15);
    cfg.inlet_temp_c = float(flow.inlet_temperature_k - 273.15);
    cfg.radiator_g_w_k = float(flow.circulation.radiator_g_w_k);
    cfg.chiller_max_power_w = float(flow.circulation.chiller_max_power_w);
    cfg.chiller_charge_only = flow.circulation.chiller_charge_only;
    cfg.has_flow_direction = flow.has_flow_direction;
    cfg.flow_dir = flow.has_flow_direction ? flow.flow_dir : std::array<double, 3>{1., 0., 0.};
    cfg.flow_axis_label = flow.has_flow_direction ? flow.flow_axis_label : "Passive";
}

void LifecycleSolver::bind_scenario(const Scenario& scenario, LifecycleSolverConfig& cfg) {
    int count = 0;
    double q_ah = 0.;
    double v_cell = 3.2;
    for (const auto& c : scenario.cells) {
        if (!c.is_battery) continue;
        ++count;
        if (c.electrical.nominal_capacity_coulomb > 0.)
            q_ah = c.electrical.nominal_capacity_coulomb / 3600.;
        if (c.electrical.reversible_voltage_floor_v > 1.5)
            v_cell = c.electrical.reversible_voltage_floor_v;
        else if (c.conversion.full_charge_energy_j > 0. && c.electrical.nominal_capacity_coulomb > 0.)
            v_cell = std::clamp(c.conversion.full_charge_energy_j / c.electrical.nominal_capacity_coulomb, 2.0, 4.2);
        else if (c.material_id.find("lfp") != std::string::npos || c.material_id.find("a123") != std::string::npos)
            v_cell = 3.20;
        else
            v_cell = 3.65;
    }
    cfg.series_count = std::max(1, count);
    cfg.nominal_cell_v = float(v_cell);
    if (q_ah > 0. && q_ah < 20.) {
        cfg.charge_current_a = float(std::clamp(q_ah * 1.5, 1.0, 40.0));
        cfg.discharge_current_a = float(std::clamp(q_ah * 1.0, 1.0, 30.0));
        cfg.station_power_kw = 0.f;
    } else if (q_ah >= 100.) {
        cfg.charge_current_a = 200.f;
        cfg.discharge_current_a = 150.f;
        cfg.station_power_kw = 10.f;
    }
    cfg.busbar_fault_cell = std::clamp(count / 2, 0, std::max(0, count - 1));
    reset(scenario, cfg);
}

void LifecycleSolver::randomize_seed() {
    const auto ticks = static_cast<std::uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    seed_nonce_ = (seed_nonce_ * 6364136223846793005ULL + 1442695040888963407ULL) ^ ticks;
    if (seed_nonce_ == 0) seed_nonce_ = 1ULL;
}

void LifecycleSolver::reset(const Scenario& scenario, const LifecycleSolverConfig& cfg) {
    cells_.clear();
    cell_ids_.clear();
    history_.clear();
    completed_cycles_ = 0;
    bms_latched_cutoff_ = false;
    runaway_triggered_ = false;
    trigger_cycle_ = -1;
    trigger_cell_index_ = -1;
    trigger_cell_id_.clear();
    trigger_reason_.clear();

    double total_cell_vol = 0.;
    double xmin = 1e9, xmax = -1e9;
    const double init_age = std::clamp(double(cfg.initial_aging_pct) * 0.01, 0., 0.5);
    const bool has_spread = (cfg.capacity_spread_pct > 0.f) || (cfg.dcir_spread_pct > 0.f) ||
                            (cfg.cooling_spread_pct > 0.f) || (cfg.busbar_fault_prob > 0.f);
    std::mt19937_64 spread_rng(seed_nonce_ != 0 ? (seed_nonce_ ^ 0xA5A55A5AF0F00F0FULL) : 0x51A7BEEF12345678ULL);
    std::normal_distribution<double> std_norm(0.0, 1.0);

    for (std::size_t i = 0; i < scenario.cells.size(); ++i) {
        const auto& c = scenario.cells[i];
        if (!c.is_battery) continue;
        LifecycleCellState rt;
        rt.scenario_index = static_cast<int>(i);
        rt.id = c.id;
        rt.x = c.position_m.x;
        rt.y = c.position_m.y;
        rt.z = c.position_m.z;
        rt.capacity_j_k = std::max(10., c.heat_capacity_j_per_k);
        rt.wetted_area_m2 = cell_wetted_area(c);
        rt.r0_ohm = (c.electrical.enabled && c.electrical.resistance_ohm > 1e-6) ? c.electrical.resistance_ohm : 0.00025;
        rt.q_nom_c = (c.electrical.nominal_capacity_coulomb > 10.) ? c.electrical.nominal_capacity_coulomb : 1.13e6;
        if (has_spread) {
            if (cfg.capacity_spread_pct > 0.f) {
                const double m_q = std::clamp(1.0 + std_norm(spread_rng) * (double(cfg.capacity_spread_pct) * 0.01), 0.70, 1.30);
                rt.q_nom_c *= m_q;
            }
            if (cfg.dcir_spread_pct > 0.f) {
                const double m_r = std::clamp(1.0 + std_norm(spread_rng) * (double(cfg.dcir_spread_pct) * 0.01), 0.50, 2.00);
                rt.r0_ohm *= m_r;
            }
            if (cfg.cooling_spread_pct > 0.f) {
                const double m_h = std::clamp(1.0 + std_norm(spread_rng) * (double(cfg.cooling_spread_pct) * 0.01), 0.45, 1.65);
                rt.wetted_area_m2 *= m_h;
            }
        }
        rt.thickness_m = !c.dimensions_m.empty() ? std::max(0.005, c.dimensions_m[0]) : 0.05;
        rt.conv = c.conversion;
        rt.elec = c.electrical;

        // Precompute exact SOC-averaged R(SOC) log-response and Peltier dU_oc/dT from native ElectricalLaw
        if (rt.elec.soc_log_response.count > 0)
            rt.soc_mean_log_r = mean_soc_table(rt.elec.soc_log_response, 0.25, 0.85);
        if (rt.elec.entropic_soc_response.count > 0) {
            rt.entropic_chg_v_k = mean_soc_table(rt.elec.entropic_soc_response, 0.30, 0.80);
            rt.entropic_dis_v_k = mean_soc_table(rt.elec.entropic_soc_response, 0.20, 0.70);
        } else {
            rt.entropic_chg_v_k = rt.elec.entropic_v_per_k;
            rt.entropic_dis_v_k = rt.elec.entropic_v_per_k;
        }

        // Optional explicit per-cell ambient boundary conductance (0D mode for Cloud compatibility)
        if (cfg.explicit_cell_conductance_w_k > 0.f) {
            rt.explicit_g_amb_w_k = double(cfg.explicit_cell_conductance_w_k);
        } else {
            double g_amb = 0.;
            for (const auto& b : scenario.boundaries)
                if (b.cell_index == i) g_amb += b.conductance_w_per_k;
            rt.explicit_g_amb_w_k = g_amb;
        }
        if (has_spread && cfg.cooling_spread_pct > 0.f && rt.explicit_g_amb_w_k > 0.) {
            const double m_g = std::clamp(1.0 + std_norm(spread_rng) * (double(cfg.cooling_spread_pct) * 0.01), 0.45, 1.65);
            rt.explicit_g_amb_w_k *= m_g;
        }

        // Strictly initialize aging from cfg.initial_aging_pct (never inherit stale escalated damage)
        rt.d1 = init_age;
        rt.soh = std::max(0.05, 1.0 - init_age);
        rt.d_th_cum = 0.;
        rt.x_cal = 0.;
        rt.busbar_ox_ohm = 0.;
        if (rt.conv.cyclic_aging.enabled) {
            initialize_cyclic_aging_dose(rt.conv.cyclic_aging, init_age, rt.x_sei, rt.x_knee, &rt.x_cal);
            initialize_degradation_breakdown(rt.conv.cyclic_aging, init_age, rt.breakdown);
        } else {
            rt.breakdown = {};
            rt.breakdown.sei = init_age;
        }
        if (rt.conv.enabled) {
            rt.conv.initial_plating_fraction = std::clamp(rt.breakdown.plating, 0., 0.5);
            rt.conv.thermal_onset_shift_k =
                compute_thermal_onset_shift_k(rt.conv, rt.d1, rt.conv.initial_plating_fraction);
        }
        rt.hazard = 0.;
        rt.hazard_threshold = std::max(
            0.15, internal_short_threshold(
                      internal_short_cell_key(c.id, c.conversion.internal_short_seed ^ seed_nonce_)));
        rt.temp_k = 273.15 + double(cfg.inlet_temp_c);

        total_cell_vol += cell_volume_m3(c);
        xmin = std::min(xmin, rt.x);
        xmax = std::max(xmax, rt.x);
        cell_ids_.push_back(c.id);
        cells_.push_back(std::move(rt));
    }
    if (cells_.empty()) return;

    // Optional probabilistic latent busbar/tab contact defect across the pack
    if (cfg.busbar_fault_prob > 0.f && !cfg.busbar_fault_enabled && cfg.busbar_fault_mohm > 0.f) {
        std::uniform_real_distribution<double> uni01(0.0, 1.0);
        if (uni01(spread_rng) < std::clamp(double(cfg.busbar_fault_prob), 0.0, 1.0)) {
            std::uniform_int_distribution<std::size_t> pick(0, cells_.size() - 1);
            cells_[pick(spread_rng)].busbar_ox_ohm += double(cfg.busbar_fault_mohm) * 1e-3;
        }
    }

    x_min_ = xmin;
    x_max_ = (xmax > xmin + 1e-6) ? xmax : (xmin + 1.0);
    double free_gas_vol = 0.;
    for (const auto& g : scenario.gas_compartments)
        if (g.owner_cell < 0) free_gas_vol += g.volume_m3;
    fluid_bath_volume_m3_ = free_gas_vol > 1e-4 ? free_gas_vol : std::max(0.002, total_cell_vol * 0.45);
    fluid_bath_temp_k_ = 273.15 + double(cfg.inlet_temp_c);
    fluid_aging_fraction_ = 0.0;
    const auto med = resolve_cavity_medium(cfg);
    fluid_bdv_fresh_kv_ = med.is_liquid() ? med.fresh_bdv_kv : 0.0;

    flow_order_.resize(cells_.size());
    std::iota(flow_order_.begin(), flow_order_.end(), 0);
    std::array<double, 3> fdir = cfg.flow_dir;
    const double fn = std::sqrt(fdir[0] * fdir[0] + fdir[1] * fdir[1] + fdir[2] * fdir[2]);
    if (fn > 1e-6) {
        fdir[0] /= fn;
        fdir[1] /= fn;
        fdir[2] /= fn;
    } else {
        fdir = {1., 0., 0.};
    }
    auto proj = [&](const LifecycleCellState& c) {
        return c.x * fdir[0] + c.y * fdir[1] + c.z * fdir[2];
    };
    double pmin = 1e9, pmax = -1e9;
    for (const auto& c : cells_) {
        const double p = proj(c);
        pmin = std::min(pmin, p);
        pmax = std::max(pmax, p);
    }
    std::sort(flow_order_.begin(), flow_order_.end(), [&](int a, int b) {
        const double pa = proj(cells_[a]), pb = proj(cells_[b]);
        if (std::abs(pa - pb) > 1e-4) return pa < pb;
        if (std::abs(cells_[a].y - cells_[b].y) > 1e-4) return cells_[a].y < cells_[b].y;
        return cells_[a].z < cells_[b].z;
    });
    for (auto& c : cells_)
        c.flow_pos = (pmax > pmin + 1e-6) ? std::clamp((proj(c) - pmin) / (pmax - pmin), 0., 1.) : 0.5;

    // Derive physical immersion cooling slot geometry (gap, wetted span, path length, parallel lanes)
    // using the shared enclosure_medium helper (identical to 3D CUDA immersion boundaries).
    {
        std::vector<ImmersionCellFootprint> footprints;
        footprints.reserve(cells_.size());
        for (const auto& cell : cells_) {
            const auto& sc = scenario.cells[static_cast<std::size_t>(cell.scenario_index)];
            ImmersionCellFootprint fp;
            fp.center_m = {cell.x, cell.y, cell.z};
            fp.is_cylinder = (sc.shape == ShapeKind::Cylinder);
            if (sc.shape == ShapeKind::Cylinder && sc.dimensions_m.size() >= 2) {
                const double d = 2.0 * std::max(0.002, sc.dimensions_m[0]);
                const double h = std::max(0.01, sc.dimensions_m[1]);
                fp.extents_m = {d, d, h};
            } else if (sc.dimensions_m.size() >= 3) {
                fp.extents_m = {std::max(0.002, sc.dimensions_m[0]), std::max(0.002, sc.dimensions_m[1]),
                                std::max(0.002, sc.dimensions_m[2])};
            }
            footprints.push_back(fp);
        }
        channel_geom_ = derive_immersion_channel_geometry(footprints, fdir, double(cfg.immersion_channel_gap_m));

        // Compute per-cell contact area with optional external cold plate(s)
        if (cfg.cold_plate_enabled && cfg.cold_plate_h_comb_w_m2k > 0.f && !footprints.empty()) {
            double z_min = 1e9, z_max = -1e9, x_lo = 1e9, x_hi = -1e9, y_lo = 1e9, y_hi = -1e9;
            for (const auto& fp : footprints) {
                z_min = std::min(z_min, fp.center_m[2] - 0.5 * fp.extents_m[2]);
                z_max = std::max(z_max, fp.center_m[2] + 0.5 * fp.extents_m[2]);
                x_lo = std::min(x_lo, fp.center_m[0] - 0.5 * fp.extents_m[0]);
                x_hi = std::max(x_hi, fp.center_m[0] + 0.5 * fp.extents_m[0]);
                y_lo = std::min(y_lo, fp.center_m[1] - 0.5 * fp.extents_m[1]);
                y_hi = std::max(y_hi, fp.center_m[1] + 0.5 * fp.extents_m[1]);
            }
            const double tol = 4e-3;
            for (std::size_t i = 0; i < cells_.size(); ++i) {
                const auto& fp = footprints[i];
                double a_cp = 0.0;
                const double base_a = fp.is_cylinder
                                          ? (3.14159265358979323846 * 0.25 * fp.extents_m[0] * fp.extents_m[0])
                                          : (fp.extents_m[0] * fp.extents_m[1]);
                if (cfg.cold_plate_mount == "bottom" || cfg.cold_plate_mount == "top_bottom") {
                    if (fp.center_m[2] - 0.5 * fp.extents_m[2] <= z_min + tol)
                        a_cp += base_a;
                    if (cfg.cold_plate_mount == "top_bottom" &&
                        fp.center_m[2] + 0.5 * fp.extents_m[2] >= z_max - tol)
                        a_cp += base_a;
                } else if (cfg.cold_plate_mount == "sides_x") {
                    const double side_a = fp.extents_m[1] * fp.extents_m[2] * (fp.is_cylinder ? 0.5 : 1.0);
                    if (fp.center_m[0] - 0.5 * fp.extents_m[0] <= x_lo + tol) a_cp += side_a;
                    if (fp.center_m[0] + 0.5 * fp.extents_m[0] >= x_hi - tol) a_cp += side_a;
                } else if (cfg.cold_plate_mount == "sides_y") {
                    const double side_a = fp.extents_m[0] * fp.extents_m[2] * (fp.is_cylinder ? 0.5 : 1.0);
                    if (fp.center_m[1] - 0.5 * fp.extents_m[1] <= y_lo + tol) a_cp += side_a;
                    if (fp.center_m[1] + 0.5 * fp.extents_m[1] >= y_hi - tol) a_cp += side_a;
                }
                cells_[i].cold_plate_area_m2 = a_cp;
            }
        }
    }

    // Inter-cell conductive coupling across dielectric gap + explicit directed_geometry contacts
    // (e.g. clamped pouch/prismatic face-to-face interfaces built from stack clamping pressure).
    if (!(cfg.explicit_cell_conductance_w_k > 0.f)) {
        std::vector<int> owner_bat(scenario.cells.size(), -1);
        for (std::size_t bi = 0; bi < cells_.size(); ++bi) {
            const int sc_idx = cells_[bi].scenario_index;
            if (sc_idx >= 0 && sc_idx < int(owner_bat.size()))
                owner_bat[static_cast<std::size_t>(sc_idx)] = static_cast<int>(bi);
        }
        for (std::size_t sc_i = 0; sc_i < scenario.cells.size(); ++sc_i) {
            if (owner_bat[sc_i] >= 0 || scenario.cells[sc_i].shell_contents_id.empty())
                continue;
            for (std::size_t bi = 0; bi < cells_.size(); ++bi) {
                if (cells_[bi].id == scenario.cells[sc_i].shell_contents_id) {
                    owner_bat[sc_i] = static_cast<int>(bi);
                    break;
                }
            }
        }
        std::vector<std::vector<double>> g_pair(cells_.size(), std::vector<double>(cells_.size(), 0.));
        for (std::size_t i = 0; i < cells_.size(); ++i) {
            for (std::size_t j = i + 1; j < cells_.size(); ++j) {
                const double dist = std::hypot(cells_[i].x - cells_[j].x, cells_[i].y - cells_[j].y);
                const double scale = std::max(cells_[i].thickness_m, 0.02);
                if (dist > 0. && dist < scale * 2.8) {
                    const double g_ij = med.conductivity_w_m_k * 0.25 *
                                        std::min(cells_[i].wetted_area_m2, cells_[j].wetted_area_m2) /
                                        std::max(0.003, dist * 0.15);
                    g_pair[i][j] = g_pair[j][i] = g_ij;
                }
            }
        }
        const double t_ref_k = 273.15 + double(cfg.inlet_temp_c);
        for (const auto& iface : scenario.interfaces) {
            if (iface.radiative || iface.lumped_heater || iface.law.kind != TransitionKind::DirectedGeometry)
                continue;
            if (iface.cell_a >= owner_bat.size() || iface.cell_b >= owner_bat.size())
                continue;
            const int bi = owner_bat[iface.cell_a];
            const int bj = owner_bat[iface.cell_b];
            if (bi < 0 || bj < 0 || bi == bj)
                continue;
            const double g_dir =
                evaluate_directed_geometry(iface.law, {}, 0, t_ref_k, t_ref_k, 0., 0., 0., 1., 0.)
                    .conductance_w_per_k;
            if (g_dir > g_pair[static_cast<std::size_t>(bi)][static_cast<std::size_t>(bj)]) {
                g_pair[static_cast<std::size_t>(bi)][static_cast<std::size_t>(bj)] = g_dir;
                g_pair[static_cast<std::size_t>(bj)][static_cast<std::size_t>(bi)] = g_dir;
            }
        }
        for (std::size_t i = 0; i < cells_.size(); ++i) {
            for (std::size_t j = i + 1; j < cells_.size(); ++j) {
                if (g_pair[i][j] > 0.) {
                    cells_[i].neighbors.push_back({static_cast<int>(j), g_pair[i][j]});
                    cells_[j].neighbors.push_back({static_cast<int>(i), g_pair[i][j]});
                }
            }
        }
    }

    cell_capacity_ah_ = cells_.front().q_nom_c / 3600.;
    pack_nominal_v_ = double(cfg.series_count) * double(cfg.nominal_cell_v);
    pack_energy_kwh_ = pack_nominal_v_ * cell_capacity_ah_ / 1000.;
    material_eps_chg_ = cells_.front().conv.charge_degradation_per_nominal_charge;
    material_prod_cond_ratio_ = std::clamp(cells_.front().elec.product_conductivity_ratio, 0.02, 0.95);
    uses_native_cyclic_aging_ = cells_.front().conv.cyclic_aging.enabled;
    if (uses_native_cyclic_aging_)
        material_aging_label_ = "Native CyclicAgingLaw (contract)";
    else if (material_eps_chg_ > 0.)
        material_aging_label_ = "Native linear R1 charge aging";
    else
        material_aging_label_ = "Thermal R1 only (no cyclic law)";
}

bool LifecycleSolver::step_cycle(const LifecycleSolverConfig& cfg) {
    if (cells_.empty() || finished(cfg)) return false;

    const bool use_explicit_0d = cfg.explicit_cell_conductance_w_k > 0.f;
    const auto med = resolve_cavity_medium(cfg);
    const bool is_gas_medium = !med.is_liquid();
    const double t_inlet_k = 273.15 + double(cfg.inlet_temp_c);
    const double t_amb_k = 273.15 + double(cfg.ambient_temp_c);
    const double flow_l_min = std::max(0., double(cfg.flow_rate_l_min));
    const double m_dot_kg_s = med.density_kg_m3 * (flow_l_min / 60000.0);
    const double fluid_cp = med.specific_heat_j_kg_k;
    const double bath_cap_j_k = std::max(500., med.density_kg_m3 * fluid_bath_volume_m3_ * fluid_cp);

    const double q_ref_l_min = is_gas_medium ? 180.0 : 12.0;
    const double fluid_visc_mult =
        dielectric_viscosity_multiplier(cfg.dielectric_law, fluid_aging_fraction_, !is_gas_medium);
    const double h_base =
        is_gas_medium
            ? (med.h_natural_w_m2_k +
               (med.h_forced_ref_w_m2_k - med.h_natural_w_m2_k) * std::pow(flow_l_min / q_ref_l_min, 0.65))
            : compute_immersion_convection_h(med, flow_l_min, channel_geom_, fluid_visc_mult);

    const double t_charge_s = std::max(60., double(cfg.charge_window_min) * 60.0);
    const double t_rest_s = std::max(60., double(cfg.discharge_rest_min) * 60.0);
    const int charge_steps = 12;
    const int rest_steps = 6;
    const double dt_chg = t_charge_s / charge_steps;
    const double dt_rest = t_rest_s / rest_steps;

    const double v_pack = std::max(3.0, double(cfg.series_count) * double(cfg.nominal_cell_v));
    const double i_station_cap =
        (cfg.station_power_kw > 0.f) ? std::min(double(cfg.charge_current_a), 1000. * cfg.station_power_kw / v_pack)
                                     : double(cfg.charge_current_a);

    double peak_t_k = 0., sum_i_chg = 0., peak_derating_reduction = 0., peak_fluid_out_k = fluid_bath_temp_k_;
    bool any_derating = false, any_cutoff = false;
    int hottest_idx = 0;

    auto read_sensor_c = [&]() -> double {
        if (cfg.sensor_mode == BmsSensorMode::PackMean) {
            double s = 0.;
            for (const auto& c : cells_) s += c.temp_k;
            return s / double(cells_.size()) - 273.15;
        }
        if (cfg.sensor_mode == BmsSensorMode::InletCell)
            return cells_[flow_order_.front()].temp_k - 273.15;
        if (cfg.sensor_mode == BmsSensorMode::OutletCell)
            return cells_[flow_order_.back()].temp_k - 273.15;
        double mx = -1e9;
        for (const auto& c : cells_) mx = std::max(mx, c.temp_k);
        return mx - 273.15;
    };

    // Exact native ElectricalLaw resistance: R_DC * exp(log_R(T) + log_R(SOC)) / eff_cond(d1)
    auto effective_resistance = [&](const LifecycleCellState& c) -> double {
        double r = c.r0_ohm;
        if (c.elec.enabled) {
            const double log_t = c.elec.temperature_log_response.count > 0
                                     ? eval_table(c.elec.temperature_log_response, c.temp_k)
                                     : c.elec.temperature_log_slope_per_k * (c.temp_k - c.elec.reference_temperature_k);
            r = c.r0_ohm * std::exp(std::clamp(log_t + c.soc_mean_log_r, -1.5, 2.5));
        }
        const double eff_cond = effective_aged_conductivity_ratio(c.elec, c.conv, c.d1, c.breakdown);
        double r_eff = r / eff_cond;
        if (c.elec.enabled && c.elec.max_resistance_ohm > c.elec.min_resistance_ohm && c.elec.min_resistance_ohm > 0.)
            r_eff = std::clamp(r_eff, c.elec.min_resistance_ohm, c.elec.max_resistance_ohm);
        return r_eff;
    };

    double peak_fluid_in_k = t_inlet_k;
    const double t_cp_k = 273.15 + double(cfg.cold_plate_temp_c);
    auto advance_thermal_substep = [&](double dt, double current_a, bool charging) {
        const bool is_open_ambient = (cfg.loop_type == "open_ambient");
        const bool is_chiller_active =
            (cfg.loop_type == "active_chiller") && (!cfg.chiller_charge_only || charging);
        const bool is_closed_radiator = (cfg.loop_type == "closed_radiator") ||
                                        (cfg.loop_type == "active_chiller" && !is_chiller_active);
        const bool cp_active_now = cfg.cold_plate_enabled && cfg.cold_plate_h_comb_w_m2k > 0.f &&
                                   (!cfg.cold_plate_charge_only || charging);
        const double loop_effectiveness = flow_l_min > 0.05 ? (flow_l_min / (flow_l_min + 1.5)) : 0.0;
        double t_fluid_start_k = t_amb_k;
        if (!use_explicit_0d) {
            if (is_open_ambient)
                t_fluid_start_k = t_amb_k * loop_effectiveness + fluid_bath_temp_k_ * (1.0 - loop_effectiveness);
            else if (is_closed_radiator)
                t_fluid_start_k = fluid_bath_temp_k_;
            else
                t_fluid_start_k = t_inlet_k * loop_effectiveness + fluid_bath_temp_k_ * (1.0 - loop_effectiveness);
        }
        double t_fluid_local = t_fluid_start_k;
        const double g_rad_eff =
            double(cfg.radiator_g_w_k) * (flow_l_min > 0.05 ? std::min(1.0, flow_l_min / (is_gas_medium ? 60.0 : 6.0)) : 0.04);
        double total_q_to_fluid = 0.;

        std::vector<double> next_t(cells_.size());
        for (int idx : flow_order_) {
            auto& c = cells_[idx];
            const double r_cell = effective_resistance(c);
            double q_joule = current_a * current_a * (r_cell + c.busbar_ox_ohm);
            if (cfg.busbar_fault_enabled && idx == cfg.busbar_fault_cell)
                q_joule += current_a * current_a * (double(cfg.busbar_fault_mohm) * 1e-3);

            // Exact native Peltier entropic heat: Q_rev = -I_signed * T * (dU_oc/dT)
            // Convention: positive I = charge (endothermic when dU/dT > 0), negative I = discharge
            const double signed_i = charging ? current_a : -current_a;
            const double du_dt = charging ? c.entropic_chg_v_k : c.entropic_dis_v_k;
            const double q_rev = -signed_i * c.temp_k * du_dt;

            // Chemical R2 self-heating directly from native ConversionLaw (shifted by aging/plating thermal-onset depression)
            const double onset_shift_k = c.conv.enabled ? effective_onset_shift_k(c.conv) : 0.;
            const double onset_gate_k = std::max(318.15, 343.15 - onset_shift_k);
            double q_chem = 0.;
            if (c.conv.enabled && c.conv.mass_kg > 0. && c.conv.net_heat_j_per_kg > 0. && c.temp_k > onset_gate_k) {
                const double k2 = completion_rate(c.conv, c.temp_k);
                const double reactive_mass = c.conv.mass_kg * std::max(0.05, c.d1);
                q_chem = k2 * reactive_mass * c.conv.net_heat_j_per_kg;
            }

            double g_fluid = 0.;
            if (use_explicit_0d) {
                g_fluid = std::max(1e-4, c.explicit_g_amb_w_k);
            } else {
                double h_eff = h_base;
                const double t_c = c.temp_k - 273.15;
                if (t_c > med.boiling_point_c + 55.0)
                    h_eff = std::min(h_eff, 25.0);
                else if (t_c > med.boiling_point_c)
                    h_eff = std::max(h_eff, med.h_forced_ref_w_m2_k * 1.4);
                const double edge_factor = (c.neighbors.size() >= 4) ? 0.65 : (c.neighbors.size() == 3 ? 0.78 : 0.92);
                g_fluid = h_eff * c.wetted_area_m2 * edge_factor;
            }

            double g_nb_sum = 0., g_nb_t = 0.;
            for (const auto& [nb, g_ij] : c.neighbors) {
                g_nb_sum += g_ij;
                g_nb_t += g_ij * cells_[nb].temp_k;
            }

            const double g_cp = cp_active_now ? (double(cfg.cold_plate_h_comb_w_m2k) * c.cold_plate_area_m2) : 0.0;
            const double g_tot = g_fluid + g_cp + g_nb_sum;
            const double q_in = q_joule + q_rev + q_chem;
            const double t_eq = (g_fluid * t_fluid_local + g_cp * t_cp_k + g_nb_t + q_in) / std::max(1e-6, g_tot);
            const double tau = c.capacity_j_k / std::max(1e-6, g_tot);
            const double t_new = t_eq + (c.temp_k - t_eq) * std::exp(-dt / std::max(0.5, tau));
            next_t[idx] = std::clamp(t_new, 240., 1600.);

            const double q_to_fluid = g_fluid * (0.5 * (c.temp_k + next_t[idx]) - t_fluid_local);
            total_q_to_fluid += q_to_fluid;

            if (!use_explicit_0d) {
                if (m_dot_kg_s > 1e-4)
                    t_fluid_local += std::clamp(q_to_fluid / std::max(1.0, m_dot_kg_s * fluid_cp), -5., 15.);
                else
                    t_fluid_local = fluid_bath_temp_k_;
            }

            // Thermal runaway onset check using native R2 heat vs cooling margin (shifted down by aging/Li-plating)
            if (cfg.stop_on_runaway && !runaway_triggered_) {
                const double q_cool_margin =
                    g_fluid * std::max(15., next_t[idx] - t_fluid_local) + g_cp * std::max(15., next_t[idx] - t_cp_k);
                const double tr_thresh_k = std::max(273.15 + 75.0, 273.15 + 140.0 - onset_shift_k);
                if (next_t[idx] >= tr_thresh_k || (q_chem > q_cool_margin && q_chem > 40.0)) {
                    runaway_triggered_ = true;
                    trigger_cycle_ = completed_cycles_ + 1;
                    trigger_cell_index_ = idx;
                    trigger_cell_id_ = c.id;
                    trigger_reason_ = next_t[idx] >= tr_thresh_k ? "thermal_runaway_onset" : "thermal_self_heat";
                }
            }
        }

        double max_cell_t_k = t_inlet_k;
        for (std::size_t i = 0; i < cells_.size(); ++i) {
            cells_[i].temp_k = next_t[i];
            max_cell_t_k = std::max(max_cell_t_k, next_t[i]);
        }

        if (!use_explicit_0d) {
            const double g_inlet_flush = is_closed_radiator ? 0.0 : (m_dot_kg_s * fluid_cp * 0.50);
            const double t_flush_target = is_open_ambient ? t_amb_k : t_inlet_k;
            const double g_bath_out = std::max(1e-4, g_rad_eff + g_inlet_flush);
            const double t_bath_eq =
                (total_q_to_fluid + g_rad_eff * t_amb_k + g_inlet_flush * t_flush_target) / g_bath_out;
            const double tau_bath = bath_cap_j_k / g_bath_out;
            const double bath_lo = (is_closed_radiator || is_open_ambient)
                                       ? (t_amb_k - 1.0)
                                       : (std::min(t_inlet_k, t_amb_k) - 2.0);
            const double bath_hi = std::max({max_cell_t_k, t_inlet_k, t_amb_k});
            fluid_bath_temp_k_ = std::clamp(
                t_bath_eq + (fluid_bath_temp_k_ - t_bath_eq) * std::exp(-dt / std::max(0.5, tau_bath)),
                bath_lo, bath_hi);
            peak_fluid_in_k = t_fluid_start_k;
            peak_fluid_out_k = std::max(peak_fluid_out_k, std::clamp(std::max(t_fluid_local, fluid_bath_temp_k_), bath_lo, bath_hi));
        } else {
            fluid_bath_temp_k_ = t_amb_k;
            peak_fluid_in_k = t_amb_k;
            peak_fluid_out_k = t_amb_k;
        }
    };

    // Phase 1: Charge window with custom BMS thermal derating law I(T)
    struct ChargeSubstepSample {
        double i_chg = 0.;
        std::vector<double> mid_temps_k;
    };
    std::vector<ChargeSubstepSample> charge_samples;
    charge_samples.reserve(charge_steps);
    std::vector<double> prev_temps_k(cells_.size(), t_inlet_k);

    for (int s = 0; s < charge_steps; ++s) {
        const double sensor_c = read_sensor_c();
        double frac = 1.0;
        if (cfg.bms_derating_enabled) {
            if (sensor_c >= double(cfg.bms_cutoff_c)) bms_latched_cutoff_ = true;
            else if (sensor_c <= double(cfg.bms_resume_c)) bms_latched_cutoff_ = false;
            if (bms_latched_cutoff_) {
                frac = 0.0;
                any_cutoff = true;
            } else {
                frac = double(evaluate_derating(cfg.derating_curve, float(sensor_c)));
            }
            if (frac < 0.995) any_derating = true;
        }
        const double i_chg = i_station_cap * frac;
        sum_i_chg += i_chg;
        peak_derating_reduction = std::max(peak_derating_reduction, 1.0 - frac);
        for (std::size_t i = 0; i < cells_.size(); ++i) prev_temps_k[i] = cells_[i].temp_k;
        advance_thermal_substep(dt_chg, i_chg, true);
        ChargeSubstepSample sample;
        sample.i_chg = i_chg;
        sample.mid_temps_k.resize(cells_.size());
        for (std::size_t i = 0; i < cells_.size(); ++i) {
            sample.mid_temps_k[i] = 0.5 * (prev_temps_k[i] + cells_[i].temp_k);
            if (cells_[i].temp_k > peak_t_k) {
                peak_t_k = cells_[i].temp_k;
                hottest_idx = static_cast<int>(i);
            }
        }
        charge_samples.push_back(std::move(sample));
        if (runaway_triggered_) break;
    }

    // Snapshot end-of-charge temperatures for 3D visual display
    std::vector<double> charge_end_temps_k(cells_.size(), t_inlet_k);
    for (std::size_t i = 0; i < cells_.size(); ++i)
        charge_end_temps_k[i] = cells_[i].temp_k;
    const double charge_sensor_c = read_sensor_c();

    // Phase 2: Discharge & thermal rest window
    std::vector<std::vector<double>> dis_mid_temps_k;
    std::vector<std::vector<double>> rest_mid_temps_k;
    dis_mid_temps_k.reserve(rest_steps / 2 + 1);
    rest_mid_temps_k.reserve(rest_steps - rest_steps / 2 + 1);
    if (!runaway_triggered_) {
        for (int s = 0; s < rest_steps; ++s) {
            const bool is_dis_step = (s < rest_steps / 2);
            const double i_dis = is_dis_step ? double(cfg.discharge_current_a) : 0.0;
            for (std::size_t i = 0; i < cells_.size(); ++i) prev_temps_k[i] = cells_[i].temp_k;
            advance_thermal_substep(dt_rest, i_dis, false);
            std::vector<double> mids(cells_.size());
            for (std::size_t i = 0; i < cells_.size(); ++i)
                mids[i] = 0.5 * (prev_temps_k[i] + cells_[i].temp_k);
            if (is_dis_step) {
                dis_mid_temps_k.push_back(std::move(mids));
            } else {
                rest_mid_temps_k.push_back(std::move(mids));
            }
            for (std::size_t i = 0; i < cells_.size(); ++i) {
                if (cells_[i].temp_k > peak_t_k) {
                    peak_t_k = cells_[i].temp_k;
                    hottest_idx = static_cast<int>(i);
                }
            }
            if (runaway_triggered_) break;
        }
    }

    // Phase 3: Native calibrated aging (decomposed by physical mechanism) & core internal-short exposure
    const double avg_i_chg = sum_i_chg / double(charge_steps);
    const double total_cycle_s = t_charge_s + t_rest_s;
    double min_soh = 1.0, max_r_ratio = 1.0, max_risk = 0.0, max_hazard_ratio = 0.0, sum_t_k = 0.0;
    double max_busbar_ox_ohm = 0.0;
    std::size_t worst_soh_idx = 0;

    for (std::size_t i = 0; i < cells_.size(); ++i) {
        auto& c = cells_[i];
        const double t_eval_k = std::max(charge_end_temps_k[i], c.temp_k);
        sum_t_k += t_eval_k;
        const double d_prev = c.d1;
        const double h_prev = std::max(0., 1.0 - d_prev);
        const double d_fec = (avg_i_chg * t_charge_s) / std::max(1.0, c.q_nom_c);
        const double c_rate = avg_i_chg / std::max(0.1, c.q_nom_c / 3600.0);

        // High-T R1 thermal decomposition from native ConversionLaw (>80 C fresh, lowered by plating/aging onset shift).
        double r_th = 0.;
        double d_th_step = 0.;
        const double r1_gate_k = std::max(328.15, 353.15 - effective_onset_shift_k(c.conv));
        if (c.conv.enabled && (!c.conv.cyclic_aging.enabled || t_eval_k > r1_gate_k)) {
            r_th = degradation_rate(c.conv, t_eval_k);
            const double d_th_prev = c.d_th_cum;
            c.d_th_cum = std::min(0.95, c.d_th_cum + (1.0 - c.d_th_cum) * (-std::expm1(-r_th * total_cycle_s)));
            d_th_step = std::max(0., c.d_th_cum - d_th_prev);
        }

        double plating_step = 0.;
        if (c.conv.cyclic_aging.enabled) {
            double soh_cyc = evaluate_cyclic_aging_soh(c.conv.cyclic_aging, c.x_sei, c.x_knee, c.x_cal);
            const double q_ah_cell = std::max(0.1, c.q_nom_c / 3600.0);
            const double c_dis_rate = double(cfg.discharge_current_a) / q_ah_cell;

            // Integrate cyclic + continuous calendar aging substep-by-substep across the actual
            // charge, discharge, and thermal rest temperature transients (0.5 FEC charge, 0.5 FEC discharge,
            // plus calendar time across every substep including BMS cutoff and rest intervals).
            if (!charge_samples.empty()) {
                const double sum_q_chg = avg_i_chg * t_charge_s;
                for (const auto& samp : charge_samples) {
                    const double d_fec_sub =
                        (d_fec > 0. && sum_q_chg > 1e-9) ? 0.5 * d_fec * ((samp.i_chg * dt_chg) / sum_q_chg) : 0.;
                    const double c_sub = samp.i_chg / q_ah_cell;
                    double p_sub = 0.;
                    soh_cyc = advance_cyclic_aging_decomposed(
                        c.conv.cyclic_aging, c.x_sei, c.x_knee, c.breakdown,
                        d_fec_sub, samp.mid_temps_k[i], c_sub, samp.i_chg > 0.1, &p_sub, &c.x_cal, dt_chg);
                    plating_step += p_sub;
                }
                if (!dis_mid_temps_k.empty()) {
                    const double d_fec_dis_sub = (d_fec > 0.) ? (0.5 * d_fec) / double(dis_mid_temps_k.size()) : 0.;
                    for (const auto& mids : dis_mid_temps_k) {
                        double p_sub = 0.;
                        soh_cyc = advance_cyclic_aging_decomposed(
                            c.conv.cyclic_aging, c.x_sei, c.x_knee, c.breakdown,
                            d_fec_dis_sub, mids[i], c_dis_rate > 0.05 ? c_dis_rate : c_rate, false, &p_sub, &c.x_cal,
                            dt_rest);
                        plating_step += p_sub;
                    }
                } else if (d_fec > 0.) {
                    double p_sub = 0.;
                    soh_cyc = advance_cyclic_aging_decomposed(
                        c.conv.cyclic_aging, c.x_sei, c.x_knee, c.breakdown,
                        0.5 * d_fec, t_eval_k, c_dis_rate > 0.05 ? c_dis_rate : c_rate, false, &p_sub);
                    plating_step += p_sub;
                }
                for (const auto& mids : rest_mid_temps_k) {
                    soh_cyc = advance_calendar_aging_decomposed(
                        c.conv.cyclic_aging, c.x_sei, c.x_knee, c.x_cal, c.breakdown, dt_rest, mids[i]);
                }
            } else {
                soh_cyc = advance_cyclic_aging_decomposed(
                    c.conv.cyclic_aging, c.x_sei, c.x_knee, c.breakdown, d_fec, t_eval_k, c_rate, avg_i_chg > 0.1,
                    &plating_step, &c.x_cal, total_cycle_s);
            }
            if (d_th_step > 0.)
                c.breakdown.electrolyte += d_th_step;
            c.d1 = std::clamp((1.0 - soh_cyc) + c.d_th_cum, 0., 0.95);
            c.soh = std::max(0.05, 1.0 - c.d1);
            // Keep breakdown sum strictly equal to c.d1 even if clamped at 0.95
            const double bd_sum = c.breakdown.total();
            if (bd_sum > 1e-12 && std::abs(bd_sum - c.d1) > 1e-9) {
                const double scale = c.d1 / bd_sum;
                c.breakdown.sei *= scale;
                c.breakdown.plating *= scale;
                c.breakdown.electrolyte *= scale;
                c.breakdown.lam *= scale;
            }
        } else {
            // Exact native fallback when contract omits cyclic_aging
            const double r_chg = charge_degradation_rate(c.conv, c.elec, avg_i_chg);
            const double d_inc = h_prev * (-std::expm1(-(r_chg * t_charge_s + r_th * total_cycle_s)));
            c.d1 = std::clamp(d_prev + d_inc, 0., 0.95);
            c.soh = std::max(0.05, 1.0 - c.d1);
            c.breakdown.sei += std::max(0., c.d1 - d_prev);
        }
        if (c.conv.enabled) {
            c.conv.initial_plating_fraction = std::clamp(c.breakdown.plating, 0., 0.5);
            c.conv.thermal_onset_shift_k =
                compute_thermal_onset_shift_k(c.conv, c.d1, c.conv.initial_plating_fraction);
        }

        // Pack-level terminal / busbar oxidation growth (Layer 2 pure physics law)
        {
            const double i_rms =
                std::sqrt(0.5 * (avg_i_chg * avg_i_chg + double(cfg.discharge_current_a) * double(cfg.discharge_current_a)));
            const double local_fault_dt =
                (cfg.busbar_fault_enabled && int(i) == cfg.busbar_fault_cell)
                    ? std::min(45.0, i_rms * i_rms * (double(cfg.busbar_fault_mohm) * 1e-3) * 0.25)
                    : 0.0;
            c.busbar_ox_ohm = advance_busbar_oxidation(cfg.busbar_law, c.busbar_ox_ohm, t_eval_k, i_rms, c.q_nom_c,
                                                       total_cycle_s, local_fault_dt);
            max_busbar_ox_ohm = std::max(max_busbar_ox_ohm, c.busbar_ox_ohm);
        }

        // Exact native internal_short_exposure() + metallic lithium-plating dendrite hazard contribution.
        // Track ISC hazard for both explicitly short-enabled cells and cyclic-aging cells (plating / post-knee).
        if (c.conv.enabled && (c.conv.internal_short_enabled || c.conv.cyclic_aging.enabled)) {
            const double d_delta = std::max(0., c.d1 - d_prev);
            const double r_eff = (h_prev > 1e-6 && total_cycle_s > 0.) ? (d_delta / (h_prev * total_cycle_s)) : 0.;
            if (c.conv.internal_short_enabled) {
                const double exp_step = internal_short_exposure(c.conv, d_prev, h_prev, r_eff, total_cycle_s);
                c.hazard += exp_step * 1e-4;
            } else if (c.d1 > 0.35 && d_delta > 0.) {
                // Post-knee separator wear hazard for cyclic-aging models without an explicit thermal ISC curve
                const double gate = std::clamp((c.d1 - 0.35) / 0.20, 0., 1.);
                c.hazard += (gate * total_cycle_s / std::max(0.5, c.conv.internal_short_time_s)) * 1e-4;
            }
            if (plating_step > 0. && c.breakdown.plating > 0.015) {
                c.hazard += plating_step * c.conv.cyclic_aging.plating_short_hazard_gain;
            }
            const double h_ratio = c.hazard / std::max(1e-12, c.hazard_threshold);
            max_hazard_ratio = std::max(max_hazard_ratio, h_ratio);
            if (cfg.stop_on_runaway && !runaway_triggered_ && c.hazard >= c.hazard_threshold) {
                runaway_triggered_ = true;
                trigger_cycle_ = completed_cycles_ + 1;
                trigger_cell_index_ = static_cast<int>(i);
                trigger_cell_id_ = c.id;
                const double isc_onset = c.conv.internal_short_enabled ? c.conv.internal_short_onset : 0.35;
                trigger_reason_ =
                    (c.breakdown.plating > 0.015 && c.d1 < isc_onset) ? "lithium_plating_short"
                                                                      : "internal_short";
            }
        }

        if (c.soh < min_soh) {
            min_soh = c.soh;
            worst_soh_idx = i;
        }
        const double eff_cond = effective_aged_conductivity_ratio(c.elec, c.conv, c.d1, c.breakdown);
        max_r_ratio = std::max(max_r_ratio, (1.0 / eff_cond) + c.busbar_ox_ohm / std::max(1e-5, c.r0_ohm));
        const double t_norm = std::clamp((t_eval_k - 328.15) / (413.15 - 328.15), 0., 1.);
        const double temp_risk = t_norm * t_norm;
        const double isc_risk = std::clamp(c.hazard / std::max(1e-12, c.hazard_threshold), 0., 1.);
        max_risk = std::max(max_risk, std::max(temp_risk, isc_risk));
    }

    // Dielectric immersion fluid thermo-oxidative aging (Layer 2 pure physics law)
    if (!is_gas_medium && !use_explicit_0d) {
        const double t_fluid_eff_k = 0.5 * (peak_fluid_out_k + fluid_bath_temp_k_);
        fluid_aging_fraction_ =
            advance_dielectric_aging(cfg.dielectric_law, fluid_aging_fraction_, t_fluid_eff_k, total_cycle_s);
    }

    ++completed_cycles_;

    const auto& worst_bd = cells_[worst_soh_idx].breakdown;
    LifecycleCycleRecord rec;
    rec.cycle = completed_cycles_;
    rec.t_max_c = float(peak_t_k - 273.15);
    rec.t_mean_c = float(sum_t_k / double(cells_.size()) - 273.15);
    rec.t_sensor_c = float(charge_sensor_c);
    rec.t_fluid_in_c = float(peak_fluid_in_k - 273.15);
    rec.t_fluid_out_c = float(peak_fluid_out_k - 273.15);
    rec.i_charge_a = float(avg_i_chg);
    rec.derating_pct = float(100.0 * (1.0 - peak_derating_reduction));
    rec.power_kw = float(avg_i_chg * v_pack / 1000.0);
    rec.min_soh_pct = float(min_soh * 100.0);
    rec.max_r_ratio = float(max_r_ratio);
    rec.max_risk_pct = float(max_risk * 100.0);
    rec.max_short_hazard_ratio = float(max_hazard_ratio);
    rec.loss_sei_pct = float(worst_bd.sei * 100.0);
    rec.loss_plating_pct = float(worst_bd.plating * 100.0);
    rec.loss_electrolyte_pct = float(worst_bd.electrolyte * 100.0);
    rec.loss_lam_pct = float(worst_bd.lam * 100.0);
    rec.max_busbar_ox_mohm = float(max_busbar_ox_ohm * 1000.0);
    rec.fluid_is_liquid = !is_gas_medium;
    rec.fluid_health_pct = float((1.0 - fluid_aging_fraction_) * 100.0);
    rec.fluid_viscosity_mult =
        float(dielectric_viscosity_multiplier(cfg.dielectric_law, fluid_aging_fraction_, !is_gas_medium));
    rec.fluid_bdv_kv = float(dielectric_breakdown_kv(cfg.dielectric_law, fluid_bdv_fresh_kv_, fluid_aging_fraction_));
    rec.derating_active = any_derating;
    rec.cutoff_active = any_cutoff;
    rec.runaway_triggered = runaway_triggered_;
    rec.hottest_cell = hottest_idx;
    rec.cell_temps_c.resize(cells_.size());
    rec.cell_soh.resize(cells_.size());
    rec.cell_r_ohm.resize(cells_.size());
    rec.cell_hazard_ratio.resize(cells_.size());
    for (std::size_t i = 0; i < cells_.size(); ++i) {
        rec.cell_temps_c[i] = float(std::max(charge_end_temps_k[i], cells_[i].temp_k) - 273.15);
        rec.cell_soh[i] = float(cells_[i].soh * 100.0);
        rec.cell_r_ohm[i] = float(effective_resistance(cells_[i]));
        rec.cell_hazard_ratio[i] = float(std::clamp(
            cells_[i].hazard / std::max(1e-12, cells_[i].hazard_threshold), 0.0, 1.0));
    }
    history_.push_back(std::move(rec));
    return true;
}

void LifecycleSolver::apply_state_to_scenario(Scenario& scenario, bool open_contactor) const {
    for (const auto& st : cells_) {
        if (st.scenario_index < 0 || st.scenario_index >= int(scenario.cells.size()))
            continue;
        auto& c = scenario.cells[st.scenario_index];
        c.initial_temperature_k = std::max(c.initial_temperature_k, st.temp_k);
        c.initial_temperature_field_k.clear();
        c.aging_fraction = std::clamp(st.d1, 0., 0.95);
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
            const double target_precursor = std::clamp(std::max(c.conversion.initial_precursor_fraction, st.d1), 0., 0.95);
            c.conversion.initial_precursor_fraction = target_precursor;
            if (c.conversion.initial_precursor_fraction + c.conversion.initial_charged_fraction > 1.)
                c.conversion.initial_charged_fraction = std::max(0., 1. - c.conversion.initial_precursor_fraction);
            const double h_ratio = std::clamp(st.hazard / std::max(1e-12, st.hazard_threshold), 0., 1.);
            c.conversion.initial_short_hazard_ratio = std::max(c.conversion.initial_short_hazard_ratio, h_ratio);
            c.conversion.initial_plating_fraction =
                std::max(c.conversion.initial_plating_fraction, std::clamp(st.breakdown.plating, 0., 0.5));
            c.conversion.thermal_onset_shift_k = compute_thermal_onset_shift_k(
                c.conversion, c.aging_fraction, c.conversion.initial_plating_fraction);
        }
        if (open_contactor && c.electrical.enabled) {
            c.electrical.current_a = 0.;
            c.current_profile_a.clear();
        }
    }
    if (open_contactor && !scenario.electrical_circuit.branches.empty()) {
        bool has_voltage_source = false;
        for (const auto& b : scenario.electrical_circuit.branches)
            if (b.kind == CircuitKind::VoltageSource) has_voltage_source = true;
        if (has_voltage_source) {
            // Setting a voltage source to 0 V would dead-short the bus; open the contactor by isolating the bus.
            scenario.electrical_circuit.branches.clear();
            scenario.electrical_circuit.nodes = 0;
        } else {
            for (auto& b : scenario.electrical_circuit.branches)
                if (b.kind == CircuitKind::CurrentSource) b.value = 0.;
        }
    }
}

} // namespace battery
