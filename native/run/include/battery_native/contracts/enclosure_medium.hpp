#pragma once
#include <nlohmann/json_fwd.hpp>
#include <array>
#include <string>
#include <vector>

namespace battery {

// Single source of truth for cavity medium (gas vs dielectric liquid),
// port roles (passive_vent / pressure_relief / inlet / outlet), and
// active/passive circulation shared across native/run, CUDA gas mesh,
// LifecycleSolver, Desktop ImGui, and Cloud WASM/React.

struct CavityMediumSpec {
    std::string kind = "gas"; // "gas" | "dielectric_liquid"
    std::string preset = "air";
    std::string name = "Air (23.2% O2)";
    double density_kg_m3 = 1.18;
    double specific_heat_j_kg_k = 1005.;
    double conductivity_w_m_k = 0.026;
    double viscosity_pa_s = 1.85e-5;
    double boiling_point_c = 999.;
    double oxidizer_mass_fraction = 0.232;
    double initial_temperature_k = 298.15;
    double h_natural_w_m2_k = 9.;
    double h_forced_ref_w_m2_k = 32.; // at reference 12 L/min (liquid) or ~360 L/min (gas)
    double fresh_bdv_kv = 65.;        // fresh dielectric breakdown voltage [kV] (IEC 60156; 0 for gas)
    std::array<float, 3> tint_rgb{0.48f, 0.62f, 0.78f};

    bool is_liquid() const { return kind == "dielectric_liquid"; }
};

struct CirculationSpec {
    std::string mode = "passive";           // "passive" | "forced"
    std::string drive_mode = "flow_rate";   // "flow_rate" | "delta_p" | "pump_power"
    double flow_rate_l_min = 0.;            // volumetric flow [L/min]
    double delta_p_pa = 0.;                 // head / pressure differential [Pa]
    double pump_power_w = 0.;               // drive electrical/shaft power [W]
    double pump_efficiency = 0.65;          // 0.05..0.98
    std::string loop_type = "open_ambient"; // "open_ambient" | "closed_radiator" | "active_chiller"
    double inlet_temperature_k = 298.15;    // chiller setpoint or initial coolant temp
    double ambient_temperature_k = 298.15;
    double radiator_g_w_k = 180.;
    double chiller_max_power_w = 5000.;
    bool chiller_charge_only = false;       // true = active chiller on during charging only; passive on road/discharge

    bool is_forced() const { return mode == "forced"; }
};

struct EnclosureFlowAnalysis {
    bool valid = true;
    bool forced_active = false;
    bool has_inlet = false;
    bool has_outlet = false;
    int inlet_count = 0;
    int outlet_count = 0;
    int passive_vent_count = 0;
    int relief_count = 0;
    double total_inlet_area_m2 = 0.;
    double total_outlet_area_m2 = 0.;
    double effective_flow_l_min = 0.;
    double effective_flow_m3_s = 0.;
    double effective_delta_p_pa = 0.;
    double effective_pump_power_w = 0.;
    double inlet_velocity_m_s = 0.;
    double inlet_temperature_k = 298.15;
    bool has_flow_direction = false;
    std::array<double, 3> inlet_centroid_m{0., 0., 0.};
    std::array<double, 3> outlet_centroid_m{0., 0., 0.};
    std::array<double, 3> flow_dir{1., 0., 0.};
    std::string flow_axis_label = "+X";
    std::string status_code = "ok"; // "ok" | "missing_ports" | "missing_inlet" | "missing_outlet" | "warning_liquid_vent"
    std::string message;
    CavityMediumSpec medium;
    CirculationSpec circulation;
};

struct ImmersionCellFootprint {
    std::array<double, 3> center_m{0., 0., 0.};
    std::array<double, 3> extents_m{0.05, 0.10, 0.15};
    bool is_cylinder = false;
};

struct ImmersionChannelGeometry {
    double gap_m = 0.0025;          // effective fluid gap between adjacent cells [m]
    double channel_width_m = 0.10;  // wetted span perpendicular to flow and gap [m]
    double channel_length_m = 0.15; // characteristic flow path length along cell [m]
    double parallel_channels = 8.0; // number of parallel flow lanes sharing pack flow
};

// Derive physical immersion slot geometry (median inter-cell gap, wetted span, path length,
// parallel flow lanes) from 3D battery cell footprints and flow direction. Shared across
// LifecycleSolver (1D aging) and enclosure_gas_mesh (3D CUDA immersion boundaries).
ImmersionChannelGeometry derive_immersion_channel_geometry(
    const std::vector<ImmersionCellFootprint>& cells,
    const std::array<double, 3>& flow_dir,
    double gap_override_m = 0.0);

// Calibrated dimensionless Graetz-Leveque + Churchill-Usagi mixed convection law for
// dielectric immersion cooling channels (calibrated on 43 steady-state open-slot runs
// spanning 2/6/10 mm gaps and 0.5-2.0 L/min, blind hold-out relRMSE 7.38%).
// Returns medium.h_natural_w_m2_k smoothly at zero flow.
double compute_immersion_convection_h(const CavityMediumSpec& medium, double pack_flow_l_min,
                                      const ImmersionChannelGeometry& geom,
                                      double viscosity_multiplier = 1.0);

// Catalog of built-in gas & dielectric liquid presets.
std::vector<CavityMediumSpec> cavity_medium_presets();
CavityMediumSpec cavity_medium_preset(const std::string& preset_id);
nlohmann::json cavity_medium_presets_json();

nlohmann::json cavity_medium_to_json(const CavityMediumSpec& spec);
CavityMediumSpec cavity_medium_from_json(const nlohmann::json& j, double fallback_temp_k = 298.15,
                                         double fallback_o2 = 0.232);

nlohmann::json circulation_to_json(const CirculationSpec& spec);
CirculationSpec circulation_from_json(const nlohmann::json& j, double fallback_ambient_k = 298.15);

// Resolve primary editable enclosure ID from an experiment document (empty if none).
std::string primary_enclosure_id(const nlohmann::json& experiment);

// Parse medium & circulation for a given enclosure (returns sensible legacy defaults when absent).
CavityMediumSpec parse_enclosure_medium(const nlohmann::json& experiment, const std::string& case_id);
CirculationSpec parse_enclosure_circulation(const nlohmann::json& experiment, const std::string& case_id);

// Compute hydraulic flow, pressure head, pump/fan power, flow vector (inlet -> outlet), and port validation.
EnclosureFlowAnalysis analyze_enclosure_flow(const nlohmann::json& experiment, const std::string& case_id);
nlohmann::json analyze_enclosure_flow_json(const nlohmann::json& experiment, const std::string& case_id);

// Shared contract mutations called identically by Desktop ImGui and Cloud WASM/React.
nlohmann::json set_enclosure_medium(const nlohmann::json& experiment, const std::string& case_id,
                                    const nlohmann::json& medium);
nlohmann::json set_enclosure_circulation(const nlohmann::json& experiment, const std::string& case_id,
                                         const nlohmann::json& circulation);
// 1-click helper: places a non-overlapping inlet (-axis) + outlet (+axis) pair on the case
// and optionally switches circulation to forced with a sensible default flow rate if currently passive.
nlohmann::json add_enclosure_flow_pair(const nlohmann::json& experiment, const std::string& case_id,
                                       const std::string& axis = "x", double diameter_m = 0.,
                                       bool enable_forced = true);

} // namespace battery
