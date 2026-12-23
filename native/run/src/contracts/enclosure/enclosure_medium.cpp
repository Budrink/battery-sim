#include "battery_native/contracts/enclosure_medium.hpp"
#include "battery_native/contracts/enclosure_openings.hpp"
#include "battery_native/contracts/experiment_contract.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace battery {
namespace {
using J = nlohmann::json;
constexpr double kPi = 3.14159265358979323846;

double clamp_finite(double v, double lo, double hi, double fallback) {
    if (!std::isfinite(v))
        return fallback;
    return std::clamp(v, lo, hi);
}

const J& unwrap_experiment(const J& doc) {
    if (!doc.contains("assembly") && doc.contains("metadata") && doc.at("metadata").is_object() &&
        doc.at("metadata").contains("experiment_contract") &&
        doc.at("metadata").at("experiment_contract").is_object()) {
        return doc.at("metadata").at("experiment_contract");
    }
    return doc;
}

const J* find_gas_mesh_spec(const J& exp, const std::string& case_id) {
    const auto assembly = exp.value("assembly", J::object());
    if (assembly.contains("gas_meshes") && assembly.at("gas_meshes").is_object() &&
        assembly.at("gas_meshes").contains(case_id)) {
        return &exp.at("assembly").at("gas_meshes").at(case_id);
    }
    if (exp.contains("metadata") && exp.at("metadata").is_object()) {
        const auto& meta = exp.at("metadata");
        if (meta.contains("editor_enclosures") && meta.at("editor_enclosures").is_object() &&
            meta.at("editor_enclosures").contains(case_id)) {
            const auto& entry = meta.at("editor_enclosures").at(case_id);
            if (entry.contains("explicit_mesh") && entry.at("explicit_mesh").is_object())
                return &entry.at("explicit_mesh");
        }
    }
    return nullptr;
}

J* mutable_gas_mesh_spec(J& exp, const std::string& case_id) {
    if (exp.contains("assembly") && exp.at("assembly").is_object() &&
        exp.at("assembly").contains("gas_meshes") && exp.at("assembly").at("gas_meshes").is_object() &&
        exp.at("assembly").at("gas_meshes").contains(case_id)) {
        return &exp["assembly"]["gas_meshes"][case_id];
    }
    if (exp.contains("metadata") && exp.at("metadata").is_object() &&
        exp.at("metadata").contains("editor_enclosures") &&
        exp.at("metadata").at("editor_enclosures").is_object() &&
        exp.at("metadata").at("editor_enclosures").contains(case_id)) {
        auto& entry = exp["metadata"]["editor_enclosures"][case_id];
        if (entry.contains("explicit_mesh") && entry.at("explicit_mesh").is_object())
            return &entry["explicit_mesh"];
    }
    return nullptr;
}

std::string find_case_gas_compartment(const J& exp, const std::string& case_id) {
    if (const auto* spec = find_gas_mesh_spec(exp, case_id)) {
        if (spec->contains("compartment") && spec->at("compartment").is_string())
            return spec->at("compartment").get<std::string>();
    }
    const auto reg = exp.value("metadata", J::object()).value("editor_enclosures", J::object());
    if (reg.is_object() && reg.contains(case_id) && reg.at(case_id).contains("gas_compartment"))
        return reg.at(case_id).at("gas_compartment").get<std::string>();
    return {};
}

double find_case_ambient_k(const J& exp, const std::string& case_id) {
    const auto reg = exp.value("metadata", J::object()).value("editor_enclosures", J::object());
    if (reg.is_object() && reg.contains(case_id) && reg.at(case_id).contains("properties")) {
        const auto& p = reg.at(case_id).at("properties");
        if (p.contains("ambient_temperature_k"))
            return clamp_finite(p.at("ambient_temperature_k").get<double>(), 150., 600., 298.15);
    }
    if (const auto* spec = find_gas_mesh_spec(exp, case_id)) {
        if (spec->contains("opening_ambient") && spec->at("opening_ambient").contains("temperature_k"))
            return clamp_finite(spec->at("opening_ambient").at("temperature_k").get<double>(), 150., 600., 298.15);
    }
    return 298.15;
}

std::string axis_label_from_dir(const std::array<double, 3>& d) {
    const double ax = std::abs(d[0]), ay = std::abs(d[1]), az = std::abs(d[2]);
    if (ax >= ay && ax >= az)
        return d[0] >= 0. ? "+X" : "-X";
    if (ay >= ax && ay >= az)
        return d[1] >= 0. ? "+Y" : "-Y";
    return d[2] >= 0. ? "+Z" : "-Z";
}

bool opening_overlaps_any(const EnclosureOpening& cand, const std::vector<EnclosureOpening>& list) {
    for (const auto& other : list) {
        if (other.face != cand.face)
            continue;
        if (cand.circle && other.circle) {
            if (std::hypot(cand.center[0] - other.center[0], cand.center[1] - other.center[1]) <
                0.5 * (cand.size[0] + other.size[0]) - 1e-12)
                return true;
        } else {
            const auto& circ = cand.circle ? cand : other;
            const auto& rect = cand.circle ? other : cand;
            if (circ.overlap({rect.center[0] - rect.size[0] / 2, rect.center[1] - rect.size[1] / 2},
                             {rect.center[0] + rect.size[0] / 2, rect.center[1] + rect.size[1] / 2}) > 1e-16)
                return true;
        }
    }
    return false;
}

} // namespace

ImmersionChannelGeometry derive_immersion_channel_geometry(
    const std::vector<ImmersionCellFootprint>& cells,
    const std::array<double, 3>& flow_dir,
    double gap_override_m) {
    ImmersionChannelGeometry geom{};
    if (cells.empty()) {
        if (gap_override_m > 0.)
            geom.gap_m = std::clamp(gap_override_m, 0.001, 0.030);
        return geom;
    }

    std::array<double, 3> fdir = flow_dir;
    const double fn = std::sqrt(fdir[0] * fdir[0] + fdir[1] * fdir[1] + fdir[2] * fdir[2]);
    if (fn > 1e-6) {
        fdir[0] /= fn;
        fdir[1] /= fn;
        fdir[2] /= fn;
    } else {
        fdir = {1., 0., 0.};
    }

    const auto& ext0 = cells.front().extents_m;
    const double cell_len_flow =
        std::abs(fdir[0]) * ext0[0] + std::abs(fdir[1]) * ext0[1] + std::abs(fdir[2]) * ext0[2];
    double span_perp = ext0[2];
    if (std::abs(fdir[2]) > 0.7)
        span_perp = std::max(ext0[0], ext0[1]);
    geom.channel_width_m = std::clamp(span_perp, 0.02, 0.50);
    geom.channel_length_m = std::clamp(std::max(cell_len_flow, 0.06), 0.06, 0.25);

    if (cells.size() >= 2) {
        std::vector<double> min_gaps;
        min_gaps.reserve(cells.size());
        for (std::size_t i = 0; i < cells.size(); ++i) {
            const auto& ci = cells[i];
            double best_gap = 1e9;
            for (std::size_t j = 0; j < cells.size(); ++j) {
                if (i == j) continue;
                const auto& cj = cells[j];
                const double dx = std::abs(ci.center_m[0] - cj.center_m[0]);
                const double dy = std::abs(ci.center_m[1] - cj.center_m[1]);
                const double dz = std::abs(ci.center_m[2] - cj.center_m[2]);
                double g = 1e9;
                if (ci.is_cylinder && cj.is_cylinder &&
                    dz < 0.5 * std::min(ci.extents_m[2], cj.extents_m[2])) {
                    const double ri = 0.5 * ci.extents_m[0], rj = 0.5 * cj.extents_m[0];
                    g = std::hypot(dx, dy) - (ri + rj);
                } else {
                    const double gx = dx - 0.5 * (ci.extents_m[0] + cj.extents_m[0]);
                    const double gy = dy - 0.5 * (ci.extents_m[1] + cj.extents_m[1]);
                    const double gz = dz - 0.5 * (ci.extents_m[2] + cj.extents_m[2]);
                    if (gy <= 0.005 && gz <= 0.005 && gx >= -0.002) g = std::min(g, std::max(0.0, gx));
                    if (gx <= 0.005 && gz <= 0.005 && gy >= -0.002) g = std::min(g, std::max(0.0, gy));
                    if (gx <= 0.005 && gy <= 0.005 && gz >= -0.002) g = std::min(g, std::max(0.0, gz));
                }
                if (g >= 0.0 && g < best_gap)
                    best_gap = g;
            }
            if (best_gap < 0.10)
                min_gaps.push_back(best_gap);
        }
        if (!min_gaps.empty()) {
            std::nth_element(min_gaps.begin(), min_gaps.begin() + min_gaps.size() / 2, min_gaps.end());
            geom.gap_m = std::clamp(min_gaps[min_gaps.size() / 2], 0.001, 0.030);
        }

        // Count distinct stream-wise layers along flow_dir to determine parallel flow lanes.
        std::vector<double> projs;
        projs.reserve(cells.size());
        for (const auto& c : cells)
            projs.push_back(c.center_m[0] * fdir[0] + c.center_m[1] * fdir[1] + c.center_m[2] * fdir[2]);
        std::sort(projs.begin(), projs.end());
        const double layer_tol = std::max(0.005, 0.45 * cell_len_flow);
        int n_layers = 1;
        double prev_p = projs.front();
        for (std::size_t k = 1; k < projs.size(); ++k) {
            if (projs[k] - prev_p > layer_tol) {
                ++n_layers;
                prev_p = projs[k];
            }
        }
        geom.parallel_channels = std::max(1.0, double(cells.size()) / double(n_layers));
    }

    if (gap_override_m > 0.)
        geom.gap_m = std::clamp(gap_override_m, 0.001, 0.030);
    return geom;
}

double compute_immersion_convection_h(const CavityMediumSpec& medium, double pack_flow_l_min,
                                      const ImmersionChannelGeometry& geom, double viscosity_multiplier) {
    const double h_nat = std::max(0.5, medium.h_natural_w_m2_k);
    if (!medium.is_liquid() || !(pack_flow_l_min > 1e-9))
        return h_nat;

    // Calibrated Graetz-Leveque parallel-slot Nusselt correlation:
    //   Nu_slot = (Gz / (Gz + 1)) * Nu_0 + C * Gz^(1/3)
    // fitted on 43 steady-state open-channel immersion runs (2/6/10 mm x 0.5-2.0 L/min):
    //   Nu_0 = 2.3514, C = 1.9007 (theoretical Leveque C = 1.85), blind hold-out relRMSE 7.38%.
    constexpr double kNu0 = 2.3514;
    constexpr double kLevequeC = 1.9007;
    constexpr double kRefViscosityPaS = 0.0085; // Synthetic PAO reference dynamic viscosity

    const double gap_m = clamp_finite(geom.gap_m, 0.001, 0.030, 0.0025);
    const double dh_m = 2.0 * gap_m;
    const double width_m = clamp_finite(geom.channel_width_m, 0.015, 2.0, 0.10);
    const double length_m = clamp_finite(geom.channel_length_m, 0.015, 2.0, 0.15);
    const double n_ch = clamp_finite(geom.parallel_channels, 1.0, 256.0, 8.0);

    const double k_f = std::max(0.01, medium.conductivity_w_m_k);
    const double rho_f = std::max(100.0, medium.density_kg_m3);
    const double cp_f = std::max(200.0, medium.specific_heat_j_kg_k);
    const double q_ch_m3_s = (pack_flow_l_min / n_ch) / 60000.0;

    // In a flat slot Dh = 2*gap and u = Q_ch / (W*gap), so u*Dh = 2*Q_ch / W.
    const double pe = rho_f * cp_f * (2.0 * q_ch_m3_s / width_m) / k_f;
    const double gz = std::max(0.0, pe * (dh_m / length_m));
    const double f_flow = gz / (gz + 1.0);
    const double nu = f_flow * kNu0 + kLevequeC * std::cbrt(gz);

    const double visc_mult = clamp_finite(viscosity_multiplier, 0.2, 20.0, 1.0);
    const double mu_eff = std::max(1e-5, medium.viscosity_pa_s * visc_mult);
    const double visc_factor = std::clamp(std::pow(kRefViscosityPaS / mu_eff, 0.25), 0.55, 2.2);

    // Preserve explicit user scaling when h_forced_ref_w_m2_k is customized away from its preset baseline.
    double user_scale = 1.0;
    for (const auto& preset : cavity_medium_presets()) {
        if (preset.is_liquid() && preset.preset == medium.preset && preset.h_forced_ref_w_m2_k > 1.0) {
            user_scale = std::clamp(medium.h_forced_ref_w_m2_k / preset.h_forced_ref_w_m2_k, 0.2, 4.0);
            break;
        }
    }

    const double h_slot = std::min(1800.0, (k_f / dh_m) * nu * visc_factor * user_scale);
    return std::cbrt(h_nat * h_nat * h_nat + h_slot * h_slot * h_slot);
}

std::vector<CavityMediumSpec> cavity_medium_presets() {
    return {
        {"gas", "air", "Air (23.2% O2)", 1.18, 1005., 0.026, 1.85e-5, 999., 0.232, 298.15, 9., 32., 0.,
         {0.48f, 0.62f, 0.78f}},
        {"gas", "inert_n2", "Inert N2 (0% O2)", 1.15, 1040., 0.026, 1.78e-5, 999., 0.0, 298.15, 9., 32., 0.,
         {0.52f, 0.58f, 0.68f}},
        {"dielectric_liquid", "synthetic_pao", "Synthetic PAO (E-Fluid)", 810., 2150., 0.145, 0.0085, 260., 0.0,
         301.15, 45., 420., 65., {0.14f, 0.56f, 0.88f}},
        {"dielectric_liquid", "dielectric_ester", "Dielectric Ester", 920., 2050., 0.165, 0.0110, 290., 0.0, 301.15,
         40., 360., 65., {0.20f, 0.62f, 0.72f}},
        {"dielectric_liquid", "silicone_oil", "Silicone Oil (PDMS)", 940., 1550., 0.135, 0.0180, 280., 0.0, 301.15,
         32., 280., 55., {0.35f, 0.52f, 0.78f}},
        {"dielectric_liquid", "fluoroketone", "Fluoroketone (2-Phase)", 1600., 1100., 0.060, 0.00064, 49., 0.0,
         298.15, 80., 650., 45., {0.16f, 0.74f, 0.82f}},
    };
}

CavityMediumSpec cavity_medium_preset(const std::string& preset_id) {
    for (const auto& p : cavity_medium_presets())
        if (p.preset == preset_id)
            return p;
    if (preset_id == "custom_liquid") {
        auto p = cavity_medium_preset("synthetic_pao");
        p.preset = "custom_liquid";
        p.name = "Custom Dielectric Liquid";
        return p;
    }
    if (preset_id == "custom_gas") {
        auto p = cavity_medium_preset("air");
        p.preset = "custom_gas";
        p.name = "Custom Gas";
        return p;
    }
    return cavity_medium_presets().front();
}

J cavity_medium_presets_json() {
    J arr = J::array();
    for (const auto& p : cavity_medium_presets())
        arr.push_back(cavity_medium_to_json(p));
    return arr;
}

J cavity_medium_to_json(const CavityMediumSpec& s) {
    return {{"kind", s.kind},
            {"preset", s.preset},
            {"name", s.name},
            {"density_kg_m3", s.density_kg_m3},
            {"specific_heat_j_kg_k", s.specific_heat_j_kg_k},
            {"conductivity_w_m_k", s.conductivity_w_m_k},
            {"viscosity_pa_s", s.viscosity_pa_s},
            {"boiling_point_c", s.boiling_point_c},
            {"oxidizer_mass_fraction", s.oxidizer_mass_fraction},
            {"initial_temperature_k", s.initial_temperature_k},
            {"h_natural_w_m2_k", s.h_natural_w_m2_k},
            {"h_forced_ref_w_m2_k", s.h_forced_ref_w_m2_k},
            {"fresh_bdv_kv", s.fresh_bdv_kv},
            {"tint_rgb", {s.tint_rgb[0], s.tint_rgb[1], s.tint_rgb[2]}}};
}

CavityMediumSpec cavity_medium_from_json(const J& j, double fallback_temp_k, double fallback_o2) {
    if (!j.is_object() || j.empty()) {
        auto s = cavity_medium_preset(fallback_o2 < 1e-4 ? "inert_n2" : "air");
        s.initial_temperature_k = fallback_temp_k;
        s.oxidizer_mass_fraction = clamp_finite(fallback_o2, 0., 1., s.oxidizer_mass_fraction);
        return s;
    }
    const std::string preset_id = j.value("preset", std::string(""));
    CavityMediumSpec s = preset_id.empty() ? cavity_medium_preset(j.value("kind", "gas") == "dielectric_liquid"
                                                                      ? "synthetic_pao"
                                                                      : "air")
                                           : cavity_medium_preset(preset_id);
    if (j.contains("kind") && j.at("kind").is_string()) {
        const auto k = j.at("kind").get<std::string>();
        if (k != "gas" && k != "dielectric_liquid")
            throw std::invalid_argument("Invalid cavity_medium.kind: expected 'gas' or 'dielectric_liquid'");
        s.kind = k;
    }
    if (!preset_id.empty())
        s.preset = preset_id;
    if (j.contains("name") && j.at("name").is_string() && !j.at("name").get<std::string>().empty())
        s.name = j.at("name").get<std::string>();
    if (j.contains("density_kg_m3"))
        s.density_kg_m3 = clamp_finite(j.at("density_kg_m3").get<double>(), 0.05, 5000., s.density_kg_m3);
    if (j.contains("specific_heat_j_kg_k"))
        s.specific_heat_j_kg_k =
            clamp_finite(j.at("specific_heat_j_kg_k").get<double>(), 100., 10000., s.specific_heat_j_kg_k);
    if (j.contains("conductivity_w_m_k"))
        s.conductivity_w_m_k =
            clamp_finite(j.at("conductivity_w_m_k").get<double>(), 0.005, 10., s.conductivity_w_m_k);
    if (j.contains("viscosity_pa_s"))
        s.viscosity_pa_s = clamp_finite(j.at("viscosity_pa_s").get<double>(), 1e-6, 10., s.viscosity_pa_s);
    if (j.contains("boiling_point_c"))
        s.boiling_point_c = clamp_finite(j.at("boiling_point_c").get<double>(), -50., 2000., s.boiling_point_c);
    if (j.contains("oxidizer_mass_fraction"))
        s.oxidizer_mass_fraction =
            clamp_finite(j.at("oxidizer_mass_fraction").get<double>(), 0., 1., s.oxidizer_mass_fraction);
    if (s.is_liquid())
        s.oxidizer_mass_fraction = 0.0; // Dielectric immersion displaces free oxygen inside the cavity.
    if (j.contains("initial_temperature_k"))
        s.initial_temperature_k =
            clamp_finite(j.at("initial_temperature_k").get<double>(), 200., 600., fallback_temp_k);
    else
        s.initial_temperature_k = clamp_finite(fallback_temp_k, 200., 600., s.initial_temperature_k);
    if (j.contains("h_natural_w_m2_k"))
        s.h_natural_w_m2_k = clamp_finite(j.at("h_natural_w_m2_k").get<double>(), 0.5, 2000., s.h_natural_w_m2_k);
    if (j.contains("h_forced_ref_w_m2_k"))
        s.h_forced_ref_w_m2_k =
            clamp_finite(j.at("h_forced_ref_w_m2_k").get<double>(), 1., 10000., s.h_forced_ref_w_m2_k);
    if (j.contains("fresh_bdv_kv"))
        s.fresh_bdv_kv = clamp_finite(j.at("fresh_bdv_kv").get<double>(), 0., 200., s.fresh_bdv_kv);
    if (!s.is_liquid())
        s.fresh_bdv_kv = 0.;
    if (j.contains("tint_rgb") && j.at("tint_rgb").is_array() && j.at("tint_rgb").size() == 3) {
        for (int i = 0; i < 3; ++i)
            s.tint_rgb[i] = float(clamp_finite(j.at("tint_rgb")[i].get<double>(), 0., 1., s.tint_rgb[i]));
    }
    return s;
}

J circulation_to_json(const CirculationSpec& c) {
    return {{"mode", c.mode},
            {"drive_mode", c.drive_mode},
            {"flow_rate_l_min", c.flow_rate_l_min},
            {"delta_p_pa", c.delta_p_pa},
            {"pump_power_w", c.pump_power_w},
            {"pump_efficiency", c.pump_efficiency},
            {"loop_type", c.loop_type},
            {"inlet_temperature_k", c.inlet_temperature_k},
            {"ambient_temperature_k", c.ambient_temperature_k},
            {"radiator_g_w_k", c.radiator_g_w_k},
            {"chiller_max_power_w", c.chiller_max_power_w},
            {"chiller_charge_only", c.chiller_charge_only}};
}

CirculationSpec circulation_from_json(const J& j, double fallback_ambient_k) {
    CirculationSpec c;
    c.ambient_temperature_k = clamp_finite(fallback_ambient_k, 200., 500., 298.15);
    c.inlet_temperature_k = c.ambient_temperature_k;
    if (!j.is_object() || j.empty())
        return c;
    c.mode = j.value("mode", std::string("passive"));
    if (c.mode != "passive" && c.mode != "forced")
        throw std::invalid_argument("Invalid circulation.mode: expected 'passive' or 'forced'");
    c.drive_mode = j.value("drive_mode", std::string("flow_rate"));
    if (c.drive_mode != "flow_rate" && c.drive_mode != "delta_p" && c.drive_mode != "pump_power")
        throw std::invalid_argument("Invalid circulation.drive_mode: expected flow_rate, delta_p, or pump_power");
    c.flow_rate_l_min = clamp_finite(j.value("flow_rate_l_min", 0.), 0., 50000., 0.);
    c.delta_p_pa = clamp_finite(j.value("delta_p_pa", 0.), 0., 500000., 0.);
    c.pump_power_w = clamp_finite(j.value("pump_power_w", 0.), 0., 50000., 0.);
    c.pump_efficiency = clamp_finite(j.value("pump_efficiency", 0.65), 0.05, 0.98, 0.65);
    c.loop_type = j.value("loop_type", std::string("open_ambient"));
    if (c.loop_type != "open_ambient" && c.loop_type != "closed_radiator" && c.loop_type != "active_chiller")
        throw std::invalid_argument(
            "Invalid circulation.loop_type: expected open_ambient, closed_radiator, or active_chiller");
    c.inlet_temperature_k = clamp_finite(j.value("inlet_temperature_k", c.inlet_temperature_k), 200., 500.,
                                         c.inlet_temperature_k);
    c.ambient_temperature_k = clamp_finite(j.value("ambient_temperature_k", c.ambient_temperature_k), 200., 500.,
                                           c.ambient_temperature_k);
    c.radiator_g_w_k = clamp_finite(j.value("radiator_g_w_k", 180.), 0., 50000., 180.);
    c.chiller_max_power_w = clamp_finite(j.value("chiller_max_power_w", 5000.), 0., 200000., 5000.);
    c.chiller_charge_only = j.value("chiller_charge_only", false) ||
                            j.value("chiller_schedule", std::string("always")) == "charge_only";
    return c;
}

std::string primary_enclosure_id(const J& raw) {
    const J& exp = unwrap_experiment(raw);
    const auto reg = exp.value("metadata", J::object()).value("editor_enclosures", J::object());
    if (reg.is_object() && !reg.empty()) {
        if (reg.contains("case"))
            return "case";
        return reg.begin().key();
    }
    const auto meshes = exp.value("assembly", J::object()).value("gas_meshes", J::object());
    if (meshes.is_object() && !meshes.empty()) {
        if (meshes.contains("case"))
            return "case";
        return meshes.begin().key();
    }
    return {};
}

CavityMediumSpec parse_enclosure_medium(const J& raw, const std::string& case_id) {
    const J& exp = unwrap_experiment(raw);
    double fallback_temp = 298.15;
    double fallback_o2 = 0.232;
    const std::string gas_id = find_case_gas_compartment(exp, case_id);
    if (!gas_id.empty() && exp.contains("assembly") && exp.at("assembly").contains("gas_network")) {
        const auto& comps = exp.at("assembly").at("gas_network").value("compartments", J::array());
        for (const auto& g : comps) {
            if (g.value("id", "") == gas_id) {
                fallback_temp = g.value("initial_temperature_k", fallback_temp);
                fallback_o2 = g.value("initial_oxidizer_mass_fraction", fallback_o2);
                break;
            }
        }
    }
    if (const auto* spec = find_gas_mesh_spec(exp, case_id)) {
        if (spec->contains("cavity_medium") && spec->at("cavity_medium").is_object())
            return cavity_medium_from_json(spec->at("cavity_medium"), fallback_temp, fallback_o2);
    }
    const auto reg = exp.value("metadata", J::object()).value("editor_enclosures", J::object());
    if (reg.is_object() && reg.contains(case_id) && reg.at(case_id).contains("cavity_medium"))
        return cavity_medium_from_json(reg.at(case_id).at("cavity_medium"), fallback_temp, fallback_o2);
    return cavity_medium_from_json(J::object(), fallback_temp, fallback_o2);
}

CirculationSpec parse_enclosure_circulation(const J& raw, const std::string& case_id) {
    const J& exp = unwrap_experiment(raw);
    const double amb_k = find_case_ambient_k(exp, case_id);
    if (const auto* spec = find_gas_mesh_spec(exp, case_id)) {
        if (spec->contains("circulation") && spec->at("circulation").is_object())
            return circulation_from_json(spec->at("circulation"), amb_k);
    }
    const auto reg = exp.value("metadata", J::object()).value("editor_enclosures", J::object());
    if (reg.is_object() && reg.contains(case_id) && reg.at(case_id).contains("circulation"))
        return circulation_from_json(reg.at(case_id).at("circulation"), amb_k);
    return circulation_from_json(J::object(), amb_k);
}

EnclosureFlowAnalysis analyze_enclosure_flow(const J& raw, const std::string& case_id) {
    const J& exp = unwrap_experiment(raw);
    EnclosureFlowAnalysis out;
    out.medium = parse_enclosure_medium(exp, case_id);
    out.circulation = parse_enclosure_circulation(exp, case_id);
    out.inlet_temperature_k =
        out.circulation.loop_type == "open_ambient" ? out.circulation.ambient_temperature_k
                                                    : out.circulation.inlet_temperature_k;

    const auto* spec = find_gas_mesh_spec(exp, case_id);
    if (!spec) {
        out.status_code = "ok";
        out.message = "No enclosure mesh defined.";
        return out;
    }

    const auto origin = spec->value("position_m", std::array<double, 3>{0., 0., 0.});
    const auto dims = spec->value("inside_dimensions_m", std::array<double, 3>{0.2, 0.2, 0.1});
    const double cd = clamp_finite(spec->value("discharge_coefficient", 0.7), 0.1, 1.0, 0.7);

    std::vector<EnclosureOpening> holes;
    try {
        holes = parse_enclosure_openings(*spec);
    } catch (...) {
        holes.clear();
    }

    std::array<double, 3> in_sum{0., 0., 0.}, out_sum{0., 0., 0.};
    bool liquid_low_vent = false;
    for (const auto& h : holes) {
        const double area = h.area();
        std::array<double, 3> pos = origin;
        pos[h.axis] += h.sign * 0.5 * dims[h.axis];
        pos[(h.axis + 1) % 3] += h.center[0];
        pos[(h.axis + 2) % 3] += h.center[1];

        if (h.role == "inlet") {
            ++out.inlet_count;
            out.total_inlet_area_m2 += area;
            for (int d = 0; d < 3; ++d)
                in_sum[d] += pos[d] * area;
        } else if (h.role == "outlet") {
            ++out.outlet_count;
            out.total_outlet_area_m2 += area;
            for (int d = 0; d < 3; ++d)
                out_sum[d] += pos[d] * area;
        } else if (h.role == "pressure_relief") {
            ++out.relief_count;
        } else {
            ++out.passive_vent_count;
            if (out.medium.is_liquid() && !(h.axis == 2 && h.sign > 0))
                liquid_low_vent = true;
        }
    }

    out.has_inlet = out.inlet_count > 0 && out.total_inlet_area_m2 > 0.;
    out.has_outlet = out.outlet_count > 0 && out.total_outlet_area_m2 > 0.;

    if (out.has_inlet) {
        for (int d = 0; d < 3; ++d)
            out.inlet_centroid_m[d] = in_sum[d] / out.total_inlet_area_m2;
    }
    if (out.has_outlet) {
        for (int d = 0; d < 3; ++d)
            out.outlet_centroid_m[d] = out_sum[d] / out.total_outlet_area_m2;
    }

    double path_len_m = 0.25;
    if (out.has_inlet && out.has_outlet) {
        const std::array<double, 3> delta{out.outlet_centroid_m[0] - out.inlet_centroid_m[0],
                                          out.outlet_centroid_m[1] - out.inlet_centroid_m[1],
                                          out.outlet_centroid_m[2] - out.inlet_centroid_m[2]};
        const double norm = std::sqrt(delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]);
        if (norm > 1e-6) {
            out.has_flow_direction = true;
            out.flow_dir = {delta[0] / norm, delta[1] / norm, delta[2] / norm};
            out.flow_axis_label = axis_label_from_dir(out.flow_dir);
            path_len_m = std::max(0.05, norm);
        }
    }

    if (!out.circulation.is_forced()) {
        out.forced_active = false;
        out.valid = true;
        if (liquid_low_vent) {
            out.status_code = "warning_liquid_vent";
            out.message = "Passive vent on side/bottom wall with liquid medium; use top (+Z) vent or pressure relief.";
        } else {
            out.status_code = "ok";
            out.message = out.medium.is_liquid() ? "Passive dielectric bath (no pump circulation)."
                                                 : "Passive gas cavity (natural/pressure-driven venting).";
        }
        return out;
    }

    // Forced circulation strictly requires both an inlet and an outlet opening.
    if (!out.has_inlet || !out.has_outlet) {
        out.valid = false;
        out.forced_active = false;
        if (!out.has_inlet && !out.has_outlet) {
            out.status_code = "missing_ports";
            out.message = "Forced circulation requires at least 1 Inlet and 1 Outlet opening on the case.";
        } else if (!out.has_inlet) {
            out.status_code = "missing_inlet";
            out.message = "Forced circulation paused: add at least 1 Inlet opening.";
        } else {
            out.status_code = "missing_outlet";
            out.message = "Forced circulation paused: add at least 1 Outlet opening.";
        }
        return out;
    }

    // Hydraulic resistance model: inlet orifice + outlet orifice + internal pack channel losses.
    const double a_in = std::max(1e-7, out.total_inlet_area_m2);
    const double a_out = std::max(1e-7, out.total_outlet_area_m2);
    const double a_ref = std::min(a_in, a_out);
    constexpr double kPackLoss = 1.5;
    const double inv_aeff2 =
        1. / (cd * cd * a_in * a_in) + 1. / (cd * cd * a_out * a_out) + kPackLoss / (a_ref * a_ref);
    const double k_quad = 0.5 * out.medium.density_kg_m3 * inv_aeff2;
    const double d_hyd = std::sqrt(4. * a_ref / kPi);
    const double k_lin = 32. * out.medium.viscosity_pa_s * path_len_m / std::max(1e-10, d_hyd * d_hyd * a_ref);
    const double eta = out.circulation.pump_efficiency;

    auto dp_of_q = [&](double q) { return k_lin * q + k_quad * q * q; };
    auto q_of_dp = [&](double dp) {
        if (!(dp > 0.))
            return 0.;
        if (!(k_quad > 0.))
            return k_lin > 0. ? dp / k_lin : 0.;
        const double disc = k_lin * k_lin + 4. * k_quad * dp;
        return std::max(0., (-k_lin + std::sqrt(std::max(0., disc))) / (2. * k_quad));
    };

    double q_m3_s = 0.;
    if (out.circulation.drive_mode == "flow_rate") {
        q_m3_s = out.circulation.flow_rate_l_min / 60000.;
    } else if (out.circulation.drive_mode == "delta_p") {
        q_m3_s = q_of_dp(out.circulation.delta_p_pa);
    } else {
        // drive_mode == "pump_power": solve Q * (k_lin * Q + k_quad * Q^2) = eta * P_pump
        const double p_hyd = out.circulation.pump_power_w * eta;
        if (p_hyd > 0.) {
            double hi = std::cbrt(p_hyd / std::max(1e-12, k_quad)) + 1e-4;
            while (hi * dp_of_q(hi) < p_hyd && hi < 1e3)
                hi *= 2.;
            double lo = 0.;
            for (int it = 0; it < 48; ++it) {
                const double mid = 0.5 * (lo + hi);
                if (mid * dp_of_q(mid) < p_hyd)
                    lo = mid;
                else
                    hi = mid;
            }
            q_m3_s = 0.5 * (lo + hi);
        }
    }

    const double dp_pa = dp_of_q(q_m3_s);
    const double power_w = (q_m3_s * dp_pa) / eta;

    out.effective_flow_m3_s = q_m3_s;
    out.effective_flow_l_min = q_m3_s * 60000.;
    out.effective_delta_p_pa = dp_pa;
    out.effective_pump_power_w = power_w;
    out.inlet_velocity_m_s = q_m3_s / a_in;
    out.forced_active = q_m3_s > 1e-9;
    out.valid = true;
    if (liquid_low_vent) {
        out.status_code = "warning_liquid_vent";
        out.message = "Warning: side/bottom passive vent with liquid medium; consider pressure relief on +Z.";
    } else {
        out.status_code = "ok";
        std::ostringstream ss;
        ss << (out.medium.is_liquid() ? "Active liquid loop (" : "Forced gas ventilation (")
           << out.flow_axis_label << "): " << std::round(out.effective_flow_l_min * 10.) / 10. << " L/min";
        out.message = ss.str();
    }
    return out;
}

J analyze_enclosure_flow_json(const J& exp, const std::string& case_id) {
    const auto a = analyze_enclosure_flow(exp, case_id);
    return {{"valid", a.valid},
            {"forced_active", a.forced_active},
            {"has_inlet", a.has_inlet},
            {"has_outlet", a.has_outlet},
            {"inlet_count", a.inlet_count},
            {"outlet_count", a.outlet_count},
            {"passive_vent_count", a.passive_vent_count},
            {"relief_count", a.relief_count},
            {"total_inlet_area_m2", a.total_inlet_area_m2},
            {"total_outlet_area_m2", a.total_outlet_area_m2},
            {"effective_flow_l_min", a.effective_flow_l_min},
            {"effective_flow_m3_s", a.effective_flow_m3_s},
            {"effective_delta_p_pa", a.effective_delta_p_pa},
            {"effective_pump_power_w", a.effective_pump_power_w},
            {"inlet_velocity_m_s", a.inlet_velocity_m_s},
            {"inlet_temperature_k", a.inlet_temperature_k},
            {"has_flow_direction", a.has_flow_direction},
            {"inlet_centroid_m", a.inlet_centroid_m},
            {"outlet_centroid_m", a.outlet_centroid_m},
            {"flow_dir", a.flow_dir},
            {"flow_axis_label", a.flow_axis_label},
            {"status_code", a.status_code},
            {"message", a.message},
            {"medium", cavity_medium_to_json(a.medium)},
            {"circulation", circulation_to_json(a.circulation)}};
}

J set_enclosure_medium(const J& input, const std::string& case_id, const J& medium_json) {
    auto next = upgrade_experiment(input);
    auto* spec = mutable_gas_mesh_spec(next, case_id);
    if (!spec)
        throw std::invalid_argument("Create a case before configuring cavity medium");

    const auto existing = parse_enclosure_medium(next, case_id);
    const auto parsed = cavity_medium_from_json(medium_json, existing.initial_temperature_k,
                                                existing.oxidizer_mass_fraction);
    const J encoded = cavity_medium_to_json(parsed);
    (*spec)["cavity_medium"] = encoded;

    if (next.contains("metadata") && next.at("metadata").contains("editor_enclosures") &&
        next.at("metadata").at("editor_enclosures").contains(case_id)) {
        next["metadata"]["editor_enclosures"][case_id]["cavity_medium"] = encoded;
    }

    // Keep the enclosure's seed gas compartment oxygen and initial temperature strictly aligned.
    const std::string gas_id = find_case_gas_compartment(next, case_id);
    if (!gas_id.empty() && next.contains("assembly") && next.at("assembly").contains("gas_network")) {
        for (auto& g : next["assembly"]["gas_network"]["compartments"]) {
            if (g.value("id", "") == gas_id) {
                g["initial_oxidizer_mass_fraction"] = parsed.oxidizer_mass_fraction;
                g["initial_temperature_k"] = parsed.initial_temperature_k;
                break;
            }
        }
    }

    // When switching from gas to liquid:
    // 1) Default loop_type from open_ambient to closed_radiator (nobody pumps dielectric oil openly).
    // 2) Clear gas vents / pressure-relief holes (keep only inlet/outlet flow ports), so a sealed
    //    dielectric bath does not retain an open top gas vent from an air-cooled enclosure.
    if (parsed.is_liquid() && !existing.is_liquid()) {
        auto circ = parse_enclosure_circulation(next, case_id);
        if (circ.loop_type == "open_ambient") {
            circ.loop_type = "closed_radiator";
            circ.inlet_temperature_k = parsed.initial_temperature_k;
            const J cjson = circulation_to_json(circ);
            (*spec)["circulation"] = cjson;
            if (next.contains("metadata") && next.at("metadata").contains("editor_enclosures") &&
                next.at("metadata").at("editor_enclosures").contains(case_id))
                next["metadata"]["editor_enclosures"][case_id]["circulation"] = cjson;
        }
        if (spec->contains("openings") && spec->at("openings").is_array()) {
            J kept = J::array();
            for (const auto& op : spec->at("openings")) {
                const std::string role = op.value("role", "passive_vent");
                if (role == "inlet" || role == "outlet")
                    kept.push_back(op);
            }
            if (kept.size() != spec->at("openings").size()) {
                next = set_enclosure_openings(next, case_id, kept);
                spec = mutable_gas_mesh_spec(next, case_id);
            }
        }
    }

    (void)compile_experiment(next);
    if (next["provenance"]["status"] != "synthetic")
        next["provenance"]["status"] = "mixed";
    return next;
}

J set_enclosure_circulation(const J& input, const std::string& case_id, const J& circulation_json) {
    auto next = upgrade_experiment(input);
    auto* spec = mutable_gas_mesh_spec(next, case_id);
    if (!spec)
        throw std::invalid_argument("Create a case before configuring circulation");

    const double amb_k = find_case_ambient_k(next, case_id);
    const auto parsed = circulation_from_json(circulation_json, amb_k);
    const J encoded = circulation_to_json(parsed);
    (*spec)["circulation"] = encoded;

    if (next.contains("metadata") && next.at("metadata").contains("editor_enclosures") &&
        next.at("metadata").at("editor_enclosures").contains(case_id)) {
        next["metadata"]["editor_enclosures"][case_id]["circulation"] = encoded;
    }

    (void)compile_experiment(next);
    if (next["provenance"]["status"] != "synthetic")
        next["provenance"]["status"] = "mixed";
    return next;
}

J add_enclosure_flow_pair(const J& input, const std::string& case_id, const std::string& axis_str,
                          double diameter_m, bool enable_forced) {
    auto next = upgrade_experiment(input);
    const auto* spec = find_gas_mesh_spec(next, case_id);
    if (!spec)
        throw std::invalid_argument("Create a case before adding inlet/outlet ports");

    int axis = 0;
    if (axis_str == "y" || axis_str == "Y")
        axis = 1;
    else if (axis_str == "z" || axis_str == "Z")
        axis = 2;
    else if (axis_str != "x" && axis_str != "X")
        throw std::invalid_argument("Invalid flow pair axis: expected x, y, or z");

    const auto dims = spec->at("inside_dimensions_m").get<std::array<double, 3>>();
    const int u = (axis + 1) % 3, v = (axis + 2) % 3;
    const double face_min = std::min(dims[u], dims[v]);
    double d = diameter_m > 0. ? diameter_m : std::min(0.030, 0.35 * face_min);
    d = std::clamp(d, 0.006, std::max(0.006, 0.75 * face_min));

    // Replace any existing inlet/outlet ports so switching flow orientation (X/Y/Z) cleanly moves
    // the flow pair without duplicating ports across axes (preserve non-flow vents/PRVs).
    J existing_json = J::array();
    for (const auto& op : spec->value("openings", J::array())) {
        const std::string role = op.value("role", "passive_vent");
        if (role != "inlet" && role != "outlet")
            existing_json.push_back(op);
    }
    J temp_spec = *spec;
    temp_spec["openings"] = existing_json;
    auto existing_holes = parse_enclosure_openings(temp_spec);

    auto make_unique_id = [&](const std::string& base) {
        std::string candidate = base;
        int n = 2;
        while (std::any_of(existing_holes.begin(), existing_holes.end(),
                           [&](const auto& h) { return h.id == candidate; }))
            candidate = base + "-" + std::to_string(n++);
        return candidate;
    };

    auto place_on_face = [&](const std::string& face, const std::string& role, const std::string& base_id) {
        const double max_u = std::max(0., 0.5 * dims[u] - 0.5 * d - 0.002);
        const double max_v = std::max(0., 0.5 * dims[v] - 0.5 * d - 0.002);
        const std::array<std::array<double, 2>, 9> offsets = {{{0., 0.},
                                                               {0.45 * max_u, 0.},
                                                               {-0.45 * max_u, 0.},
                                                               {0., 0.45 * max_v},
                                                               {0., -0.45 * max_v},
                                                               {0.45 * max_u, 0.45 * max_v},
                                                               {-0.45 * max_u, 0.45 * max_v},
                                                               {0.45 * max_u, -0.45 * max_v},
                                                               {-0.45 * max_u, -0.45 * max_v}}};
        for (const auto& off : offsets) {
            EnclosureOpening cand;
            cand.id = make_unique_id(base_id);
            cand.face = face;
            cand.role = role;
            cand.axis = axis;
            cand.sign = face[0] == '+' ? 1 : -1;
            cand.circle = true;
            cand.center = off;
            cand.size = {d, d};
            if (!opening_overlaps_any(cand, existing_holes)) {
                existing_holes.push_back(cand);
                existing_json.push_back({{"id", cand.id},
                                         {"face", cand.face},
                                         {"shape", "circle"},
                                         {"center_m", {cand.center[0], cand.center[1]}},
                                         {"size_m", {cand.size[0], cand.size[1]}},
                                         {"role", cand.role}});
                return;
            }
        }
        throw std::invalid_argument("No free space on face " + face + " for " + role + " port");
    };

    const char ax_ch = "xyz"[axis];
    place_on_face(std::string("-") + ax_ch, "inlet", std::string("inlet-") + ax_ch);
    place_on_face(std::string("+") + ax_ch, "outlet", std::string("outlet-") + ax_ch);

    next = set_enclosure_openings(next, case_id, existing_json);

    if (enable_forced) {
        auto circ = parse_enclosure_circulation(next, case_id);
        const auto med = parse_enclosure_medium(next, case_id);
        circ.mode = "forced";
        if (circ.flow_rate_l_min <= 0. && circ.delta_p_pa <= 0. && circ.pump_power_w <= 0.) {
            circ.drive_mode = "flow_rate";
            circ.flow_rate_l_min = med.is_liquid() ? 12.0 : 180.0;
        }
        if (med.is_liquid() && circ.loop_type == "open_ambient")
            circ.loop_type = "closed_radiator";
        next = set_enclosure_circulation(next, case_id, circulation_to_json(circ));
    }
    return next;
}

} // namespace battery
