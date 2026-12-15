#pragma once
#ifndef __EMSCRIPTEN__
#include "battery_native/simulation/simulation.hpp"
#else
#include "battery_native/model/model.hpp"
#include "battery_native/simulation/state.hpp"
#include "battery_native/thermal/thermal_mesh.hpp"
#endif
#include <nlohmann/json_fwd.hpp>
#include <array>
#include <memory>
#include <string>
#include <vector>

namespace battery {
// Read-only presentation state. Playback never uploads these values to a solver.
struct VisualFrame {
    double time_s = 0;
    // Object/gas temperatures below are observations, not thermodynamic state.
    // Zero for legacy recordings. Detailed device_samples remain instantaneous.
    double temperature_window_s = 0, temperature_coverage_s = 0;
    std::vector<CellState> cells;
    std::vector<InterfaceState> interfaces;
    ProcessDiagnostics process;
    std::vector<std::array<float, 4>> samples;
    const ThermalState* device_samples = nullptr;
    // Missing recorded channels are unknown, NOT measured zero flow.
    std::vector<bool> known_channels;
    // Committed controller state, not inferred from temperature or zero power.
    // Empty on older recordings: cutoff is unknown, not guessed.
    std::vector<HeatingProtocolState> heaters;
    // Remaining electrical reserve, summed from the physical thermal field.
    // Empty in archives made before this diagnostic was recorded.
    std::vector<double> charge_energy_j;
};
#ifndef __EMSCRIPTEN__
inline VisualFrame capture_visual_frame(const Simulation& simulation) {
    VisualFrame frame;
    frame.time_s = simulation.time_s();
    frame.cells = simulation.cells();
    frame.interfaces = simulation.interfaces();
    frame.process = simulation.process_diagnostics();
    frame.temperature_window_s = TemperatureObservation::window_s;
    frame.temperature_coverage_s = simulation.cell_temperature_observation().coverage_s();
    const auto& cells = simulation.cell_temperature_observation().mean_k();
    const auto& gas = simulation.gas_temperature_observation().mean_k();
    for(std::size_t i=0;i<frame.cells.size();++i) frame.cells[i].temperature_k=cells.at(i);
    for(std::size_t i=0;i<frame.process.gas.size();++i) frame.process.gas[i].temperature_k=gas.at(i);
    frame.device_samples = simulation.cuda_field();
    frame.heaters = simulation.heating_protocol_states();
    return frame;
}
// A snapshot that outlives the solver (editor preview / paused UI) must own
// its samples, never keep a pointer into reusable CUDA state.
inline VisualFrame capture_owned_visual_frame(const Simulation& simulation) {
    auto frame = capture_visual_frame(simulation);
    const auto& field = simulation.thermal_states();
    const auto& mesh = simulation.thermal_mesh();
    const auto& scenario = simulation.scenario();
    frame.samples.resize(field.size());
    frame.charge_energy_j.assign(scenario.cells.size(), 0.);
    for (std::size_t i = 0; i < field.size(); ++i) {
        const auto& v = field[i];
        frame.charge_energy_j[mesh.volumes[i].object] += v.precursor_charge_energy_j;
        const double aging = scenario.cells[mesh.volumes[i].object].aging_fraction;
        frame.samples[i] = {float(v.temperature_k), float(1-(1-aging)*(1-v.damage)),
                            v.mode == CellMode::Spent ? 1.f : 0.f, 0.f};
    }
    frame.device_samples = nullptr;
    return frame;
}
#endif
struct VisualCylinder {
    Vec3 center;
    double radius_m = 0, height_m = 0;
};
struct VisualBox {
    std::array<double, 3> low{}, high{};
};
struct GasVisualRegion {
    int compartment = -1;
    Vec3 center, size;
    // Convex XY polygon; optional exclusion for the solid battery inside it.
    std::vector<std::array<float, 2>> polygon;
    Vec3 excluded_center, excluded_size;
    std::vector<VisualCylinder> excluded_cylinders;
    // Display-only clipping. Full compartment/gradient remains unchanged.
    bool case_clipped = false;
    std::vector<VisualBox> case_clips;
};
void clip_gas_to_cases(GasVisualRegion&, const std::vector<VisualBox>&);
enum class VisualMaterialKind { Unspecified, Insulation, ThermalConductor, Enclosure, Heater };
struct CaseOpeningVisual {
    std::string id, case_id;
    std::string role = "passive_vent"; // "passive_vent" | "pressure_relief" | "inlet" | "outlet"
    double opening_pressure_pa = 121325.;
    int wall = -1, axis = 2, sign = 1;
    bool circle = true;
    Vec3 center;
    std::array<double, 2> size{};
};
struct EnclosureFlowVisual {
    bool present = false;
    bool is_liquid = false;
    bool forced_active = false;
    float effective_flow_l_min = 0.f;
    float inlet_temperature_k = 298.15f;
    bool has_flow_direction = false;
    Vec3 inlet_centroid{0., 0., 0.};
    Vec3 outlet_centroid{0., 0., 0.};
    Vec3 flow_dir{1., 0., 0.};
    std::array<float, 3> tint_rgb{0.16f, 0.72f, 0.88f};
    bool has_interior_box = false;
    Vec3 interior_low_m{0., 0., 0.};
    Vec3 interior_high_m{0., 0., 0.};
};
struct VisualGeometry {
    // Per-solid mounting: 0 = plate/legacy, 1 = lateral sleeve, 2 = end disk.
    std::vector<int> heater_shapes;
    std::vector<CaseOpeningVisual> case_openings;
    EnclosureFlowVisual enclosure_flow;
    std::vector<GasVisualRegion> gas;
    std::size_t unresolved_gas_regions = 0;
    // Presentation-only proxies. Never pass these to a solver/thermal mesher.
    std::vector<CellConfig> solid_proxies;
    std::vector<bool> hidden_planar_shells;
    std::vector<VisualMaterialKind> solid_materials;
};
VisualGeometry load_visual_geometry(const std::string& scenario_path, const Scenario&);
VisualGeometry visual_geometry_from_json(const nlohmann::json&, const Scenario&);
Vec3 project_visual_shell_point(const Scenario&, const VisualGeometry&, int shell, Vec3 point);
struct VisualShellPoint { Vec3 position, normal; };
// Same face coordinates/rupture field for all shapes; only the surface mapping
// changes. Apply the display offset after projection to avoid depth fighting.
VisualShellPoint map_visual_shell_point(const Scenario&, const VisualGeometry&, int shell,
                                        Vec3 point, Vec3 normal, double offset_m = 0);

class RecordedFrames;
struct RecordingSpatial;
class VisualReplay {
  public:
    explicit VisualReplay(const std::string& manifest);
    ~VisualReplay();
    int mesh_scale() const { return mesh_scale_; }
    bool isothermal() const { return isothermal_; }
    bool approximate() const { return compact_; }
    bool fracture_pixels_available() const { return fracture_pixels_available_; }
    double event_observation_time(double event_time) const;
    const std::string& scenario_path() const {
        return scenario_path_;
    }
    const std::vector<double>& times() const {
        return times_;
    }
    const std::vector<EventRecord>& events() const {
        return events_;
    }
    const std::string& source_label() const {
        return source_label_;
    }
    VisualFrame sample(double time, const Scenario&, const ThermalMesh&) const;

  private:
    std::unique_ptr<RecordedFrames> archive_;
    mutable std::unique_ptr<RecordingSpatial> spatial_;
    bool compact_ = false;
    bool fracture_pixels_available_ = true;
    int mesh_scale_ = 1;
    bool isothermal_ = false;
    std::string scenario_path_, source_label_;
    std::vector<std::string> objects_, channels_, gas_;
    std::vector<double> times_;
    std::vector<EventRecord> events_;
    std::vector<float> frames_;
    std::size_t stride_ = 0;
    std::size_t channel_fields_ = 8, gas_fields_ = 3;
};
} // namespace battery
