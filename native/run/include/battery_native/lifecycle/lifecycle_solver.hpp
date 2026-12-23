#pragma once
#include "battery_native/contracts/enclosure_medium.hpp"
#include "battery_native/electrical/charge_aging.hpp"
#include "battery_native/model/model.hpp"
#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace battery {

struct DeratingPoint {
    float temp_c = 25.f;
    float current_fraction = 1.f; // 0..1 multiplier on nominal charge current
};

enum class BmsSensorMode { Hotspot = 0, PackMean = 1, InletCell = 2, OutletCell = 3 };
enum class FluidPreset { SyntheticPAO = 0, DielectricEster = 1, SiliconeOil = 2, Fluoroketone = 3, AirOnly = 4 };

struct DielectricFluidSpec {
    const char* name = "";
    float density_kg_m3 = 810.f;
    float cp_j_per_kg_k = 2150.f;
    float conductivity_w_per_m_k = 0.145f;
    float boiling_point_c = 260.f;
    float h_natural_w_m2_k = 45.f;
    float h_forced_ref_w_m2_k = 420.f; // at reference flow 12 L/min
    float tint_rgb[3]{0.16f, 0.58f, 0.88f};
};

DielectricFluidSpec dielectric_fluid_spec(FluidPreset preset);

// Shared physical configuration for unified Cloud & Desktop lifecycle cycling.
struct LifecycleSolverConfig {
    int max_cycles = 3000;
    float charge_current_a = 200.f;
    float discharge_current_a = 150.f;
    float station_power_kw = 10.f; // 0 = no station power cap
    float charge_window_min = 30.f;
    float discharge_rest_min = 90.f;
    float nominal_cell_v = 3.20f;
    int series_count = 15;

    // Optional pre-aged test article state (0% = fresh; aging kinetics come strictly from cell contract)
    float initial_aging_pct = 0.f;

    // 1D cavity cooling loop (populated from enclosure contract medium + openings + circulation)
    FluidPreset fluid = FluidPreset::SyntheticPAO;
    bool use_custom_medium = false;
    CavityMediumSpec medium_spec{};
    std::string loop_type = "active_chiller"; // "open_ambient" | "closed_radiator" | "active_chiller"
    float flow_rate_l_min = 12.f;
    float inlet_temp_c = 28.f;
    float ambient_temp_c = 32.f;
    float radiator_g_w_k = 180.f;
    float chiller_max_power_w = 5000.f;
    bool chiller_charge_only = false; // true = chiller active only during charge phase
    bool has_flow_direction = true;
    std::array<double, 3> flow_dir{1., 0., 0.}; // unit vector inlet -> outlet from actual case openings
    std::string flow_axis_label = "+X";
    // Optional external cold plate / heat sink coupled to module face(s) via TIM
    bool cold_plate_enabled = false;
    std::string cold_plate_mount = "bottom"; // "bottom" | "top_bottom" | "sides_x" | "sides_y"
    float cold_plate_temp_c = 25.f;
    float cold_plate_h_comb_w_m2k = 0.f; // series TIM + Al plate + coolant film h [W/(m^2*K)]
    bool cold_plate_charge_only = false;
    // Optional explicit per-cell ambient conductance override [W/K] (> 0 uses 0D fixed-conductance mode
    // matching legacy cloud LifecycleConfig::heat_transfer_w_per_k).
    float explicit_cell_conductance_w_k = 0.f;
    // Optional immersion inter-cell channel gap override [m] (0 = auto-derived from 3D pack geometry).
    float immersion_channel_gap_m = 0.f;

    // Custom BMS thermal derating law I(T_sensor)
    bool bms_derating_enabled = true;
    BmsSensorMode sensor_mode = BmsSensorMode::Hotspot;
    float bms_cutoff_c = 60.f;
    float bms_resume_c = 52.f;
    std::vector<DeratingPoint> derating_curve = {
        {0.f, 0.45f}, {10.f, 1.00f}, {42.f, 1.00f}, {50.f, 0.55f}, {56.f, 0.20f}, {60.f, 0.00f}};

    // Fault injection for engineering "what-if" studies
    bool busbar_fault_enabled = false;
    int busbar_fault_cell = 7;
    float busbar_fault_mohm = 2.0f;

    // Optional manufacturing cell-to-cell tolerances (0 = ideal uniform pack)
    float capacity_spread_pct = 0.f;  // 1-sigma % on cell nominal capacity
    float dcir_spread_pct = 0.f;      // 1-sigma % on fresh cell DCIR
    float cooling_spread_pct = 0.f;   // 1-sigma % on per-cell cooling conductance / wetted area
    float busbar_fault_prob = 0.f;    // [0..1] per-pack probability of a latent loose tab (+busbar_fault_mohm)

    // External pack / cooling-medium aging contracts (Layer 1 POD specs)
    BusbarOxidationLaw busbar_law{};
    DielectricAgingLaw dielectric_law{};

    bool stop_on_runaway = true;
    bool auto_escalate_to_3d = false;
};

struct LifecycleCycleRecord {
    int cycle = 0;
    float t_max_c = 25.f;
    float t_mean_c = 25.f;
    float t_sensor_c = 25.f;
    float t_fluid_in_c = 25.f;
    float t_fluid_out_c = 25.f;
    float i_charge_a = 0.f;
    float derating_pct = 100.f;
    float power_kw = 0.f;
    float min_soh_pct = 100.f;
    float max_r_ratio = 1.f;
    float max_risk_pct = 0.f;
    float max_short_hazard_ratio = 0.f;
    // Decomposed degradation channels (cell worst-SOH loss_sei + loss_plating + loss_electrolyte + loss_lam == 100 - min_soh_pct)
    float loss_sei_pct = 0.f;
    float loss_plating_pct = 0.f;
    float loss_electrolyte_pct = 0.f;
    float loss_lam_pct = 0.f;
    // External pack / medium degradation channels
    float max_busbar_ox_mohm = 0.f;
    float fluid_health_pct = 100.f;
    float fluid_viscosity_mult = 1.f;
    float fluid_bdv_kv = 65.f;
    bool fluid_is_liquid = false;
    bool derating_active = false;
    bool cutoff_active = false;
    bool runaway_triggered = false;
    int hottest_cell = 0;
    std::vector<float> cell_temps_c;
    std::vector<float> cell_soh;
    std::vector<float> cell_r_ohm;
    std::vector<float> cell_hazard_ratio;
};

struct LifecycleCellState {
    int scenario_index = 0;
    std::string id;
    double x = 0., y = 0., z = 0.;
    double capacity_j_k = 5000.;
    double wetted_area_m2 = 0.08;
    double r0_ohm = 0.00025;
    double q_nom_c = 1.13e6;
    double thickness_m = 0.07;
    double flow_pos = 0.5;
    double temp_k = 300.;
    double soh = 1.0;
    double d1 = 0.0;
    double x_sei = 0.0;
    double x_knee = 0.0;
    double x_cal = 0.0;
    double d_th_cum = 0.0;
    DegradationBreakdown breakdown{};
    double busbar_ox_ohm = 0.0;
    double hazard = 0.0;
    double hazard_threshold = 1.0;
    double soc_mean_log_r = 0.0;
    double entropic_chg_v_k = 0.0;
    double entropic_dis_v_k = 0.0;
    double explicit_g_amb_w_k = 0.0;
    double cold_plate_area_m2 = 0.0;
    ConversionLaw conv;
    ElectricalLaw elec;
    std::vector<std::pair<int, double>> neighbors;
};

// Single unified physics solver used by both Cloud (`battery_job_runner`) and Desktop (`battery_sim_viewer`).
// All electrochemical aging, R(T)/R(SOC), Peltier entropy, R1/R2 thermal stability, and internal-short
// exposure laws are read strictly from the cell's native Scenario contract (`ConversionLaw` + `ElectricalLaw`).
class LifecycleSolver {
  public:
    void bind_scenario(const Scenario& scenario, LifecycleSolverConfig& cfg);
    static void apply_enclosure_flow(const EnclosureFlowAnalysis& flow, LifecycleSolverConfig& cfg);
    void reset(const Scenario& scenario, const LifecycleSolverConfig& cfg);
    void randomize_seed();
    void set_seed_nonce(std::uint64_t nonce) { seed_nonce_ = nonce; }
    std::uint64_t active_seed() const { return seed_nonce_; }
    bool step_cycle(const LifecycleSolverConfig& cfg);
    // Project final lifecycle cell temperatures & aging state onto a 3D Scenario for escalation.
    void apply_state_to_scenario(Scenario& scenario, bool open_contactor = true) const;

    static float evaluate_derating(const std::vector<DeratingPoint>& curve, float temp_c);
    static bool load_derating_csv(const std::string& path, std::vector<DeratingPoint>& out, std::string& error);
    static bool save_derating_csv(const std::string& path, const std::vector<DeratingPoint>& curve, std::string& error);

    bool ready() const { return !cells_.empty(); }
    bool finished(const LifecycleSolverConfig& cfg) const {
        return runaway_triggered_ || completed_cycles_ >= cfg.max_cycles;
    }
    bool runaway_triggered() const { return runaway_triggered_; }
    int trigger_cycle() const { return trigger_cycle_; }
    int trigger_cell_index() const { return trigger_cell_index_; }
    const std::string& trigger_cell_id() const { return trigger_cell_id_; }
    const std::string& trigger_reason() const { return trigger_reason_; }
    int completed_cycles() const { return completed_cycles_; }
    const std::vector<LifecycleCycleRecord>& history() const { return history_; }
    const std::vector<LifecycleCellState>& cells() const { return cells_; }
    const std::vector<std::string>& cell_ids() const { return cell_ids_; }
    double pack_energy_kwh() const { return pack_energy_kwh_; }
    double pack_nominal_v() const { return pack_nominal_v_; }
    double cell_capacity_ah() const { return cell_capacity_ah_; }
    double material_eps_chg() const { return material_eps_chg_; }
    double material_prod_cond_ratio() const { return material_prod_cond_ratio_; }
    bool uses_native_cyclic_aging() const { return uses_native_cyclic_aging_; }
    const std::string& material_aging_label() const { return material_aging_label_; }
    double x_min() const { return x_min_; }
    double x_max() const { return x_max_; }
    const ImmersionChannelGeometry& channel_geometry() const { return channel_geom_; }

  private:
    std::vector<LifecycleCellState> cells_;
    std::vector<int> flow_order_;
    std::vector<std::string> cell_ids_;
    std::vector<LifecycleCycleRecord> history_;
    ImmersionChannelGeometry channel_geom_{};
    double fluid_bath_temp_k_ = 301.15;
    double fluid_bath_volume_m3_ = 0.018;
    double fluid_aging_fraction_ = 0.0;
    double fluid_bdv_fresh_kv_ = 65.0;
    double pack_energy_kwh_ = 0.;
    double pack_nominal_v_ = 48.;
    double cell_capacity_ah_ = 0.;
    double material_eps_chg_ = 0.;
    double material_prod_cond_ratio_ = 0.25;
    bool uses_native_cyclic_aging_ = false;
    std::string material_aging_label_;
    double x_min_ = 0., x_max_ = 1.;
    int completed_cycles_ = 0;
    std::uint64_t seed_nonce_ = 0;
    bool bms_latched_cutoff_ = false;
    bool runaway_triggered_ = false;
    int trigger_cycle_ = -1;
    int trigger_cell_index_ = -1;
    std::string trigger_cell_id_;
    std::string trigger_reason_;
};

} // namespace battery
