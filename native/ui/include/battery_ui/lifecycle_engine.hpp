#pragma once
#include "battery_native/data/visual_frame.hpp"
#include "battery_native/lifecycle/lifecycle_solver.hpp"
#include "battery_native/thermal/thermal_mesh.hpp"
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace battery::ui {

using battery::BmsSensorMode;
using battery::DeratingPoint;
using battery::DielectricFluidSpec;
using battery::FluidPreset;
using battery::LifecycleCycleRecord;
using LifecycleTestConfig = battery::LifecycleSolverConfig;

inline DielectricFluidSpec fluid_spec(FluidPreset preset) {
    return battery::dielectric_fluid_spec(preset);
}

// Desktop UI adapter over the unified native battery::LifecycleSolver.
// Physics lives exclusively in native/run/src/lifecycle/lifecycle_solver.cpp;
// this class adds 3D visual frame synthesis and 3D CUDA escalation document generation.
class LifecycleEngine {
  public:
    void bind_scenario(const Scenario& scenario, const ThermalMesh& mesh, LifecycleTestConfig& cfg) {
        (void)mesh;
        solver_.bind_scenario(scenario, cfg);
    }
    void reset(const Scenario& scenario, const ThermalMesh& mesh, const LifecycleTestConfig& cfg) {
        (void)mesh;
        solver_.reset(scenario, cfg);
    }
    void randomize_seed() { solver_.randomize_seed(); }
    void set_seed_nonce(std::uint64_t nonce) { solver_.set_seed_nonce(nonce); }
    std::uint64_t active_seed() const { return solver_.active_seed(); }
    bool step_cycle(const LifecycleTestConfig& cfg) { return solver_.step_cycle(cfg); }

    static float evaluate_derating(const std::vector<DeratingPoint>& curve, float temp_c) {
        return battery::LifecycleSolver::evaluate_derating(curve, temp_c);
    }
    static bool load_derating_csv(const std::string& path, std::vector<DeratingPoint>& out, std::string& error) {
        return battery::LifecycleSolver::load_derating_csv(path, out, error);
    }
    static bool save_derating_csv(const std::string& path, const std::vector<DeratingPoint>& curve, std::string& error) {
        return battery::LifecycleSolver::save_derating_csv(path, curve, error);
    }

    void build_3d_visual_frame(int record_index, const Scenario& scenario, const ThermalMesh& mesh,
                               const LifecycleTestConfig& cfg, VisualFrame& out_frame) const;
    nlohmann::json build_3d_escalation_document(const nlohmann::json& base_doc, int record_index,
                                                const LifecycleTestConfig& cfg,
                                                const std::string& source_path = {}) const;

    bool ready() const { return solver_.ready(); }
    bool finished(const LifecycleTestConfig& cfg) const { return solver_.finished(cfg); }
    bool runaway_triggered() const { return solver_.runaway_triggered(); }
    int trigger_cycle() const { return solver_.trigger_cycle(); }
    int trigger_cell_index() const { return solver_.trigger_cell_index(); }
    const std::string& trigger_cell_id() const { return solver_.trigger_cell_id(); }
    const std::string& trigger_reason() const { return solver_.trigger_reason(); }
    int completed_cycles() const { return solver_.completed_cycles(); }
    const std::vector<LifecycleCycleRecord>& history() const { return solver_.history(); }
    const std::vector<std::string>& cell_ids() const { return solver_.cell_ids(); }
    double pack_energy_kwh() const { return solver_.pack_energy_kwh(); }
    double pack_nominal_v() const { return solver_.pack_nominal_v(); }
    double cell_capacity_ah() const { return solver_.cell_capacity_ah(); }
    double material_eps_chg() const { return solver_.material_eps_chg(); }
    double material_prod_cond_ratio() const { return solver_.material_prod_cond_ratio(); }
    bool uses_native_cyclic_aging() const { return solver_.uses_native_cyclic_aging(); }
    const std::string& material_aging_label() const { return solver_.material_aging_label(); }

  private:
    battery::LifecycleSolver solver_;
};

} // namespace battery::ui
