#pragma once

#include "battery_native/model/model.hpp"
#include "battery_native/render/palette.hpp"
#ifndef __EMSCRIPTEN__
#include "battery_native/simulation/simulation.hpp"
#else
#include "battery_native/thermal/thermal_mesh.hpp"
#endif
#include "battery_native/data/visual_frame.hpp"

#include <memory>
#include <vector>

namespace battery {

struct OrbitCamera {
    float yaw = -0.82f;
    float pitch = 0.34f;
    float distance = 1.75f;
    bool operator==(const OrbitCamera&) const = default;
};

struct VisualSettings {
    FieldLayer field_layer = FieldLayer::Temperature;
    float temperature_min_k = 298.15f;
    float temperature_max_k = 700.0f;
    float field_opacity = 0.82f;
    float shell_opacity = 0.11f;
    float battery_surface_opacity = 0.0f;
    bool show_interfaces = true;
    bool show_ports = false;
    bool show_gas = true;
    bool show_combustion = true;
    float flame_opacity = 0.18f; // display-only, independent of mixture opacity
    bool hot_gas_only = false; // optional temperature filter, not a gas-presence criterion
    bool show_far_gas = false;
    bool show_ruptures = true;
    bool show_flux = true;
    bool show_damage = true;
    bool show_enclosure = true;
    bool show_pads = true;
    bool show_heaters = true;
    float pad_opacity = .55f;
    float enclosure_opacity = 0.07f;
    float gas_opacity = 0.28f;
    float gas_threshold_k = 25.0f;
    float cutaway_fraction = 1.0f;
    // Display-only cavity medium & circulation animation (never alters physics).
    bool show_immersion_flow = false;
    bool immersion_is_liquid = true;
    float immersion_flow_l_min = 0.0f;
    float immersion_inlet_k = 301.15f;
    float immersion_outlet_k = 304.15f;
    std::array<float, 3> immersion_tint_rgb{0.16f, 0.72f, 0.88f};
    std::array<float, 3> immersion_flow_dir{1.0f, 0.0f, 0.0f};
    bool operator==(const VisualSettings&) const = default;
};

class SceneRenderer {
  public:
    SceneRenderer();
    ~SceneRenderer();
    SceneRenderer(const SceneRenderer&) = delete;
    SceneRenderer& operator=(const SceneRenderer&) = delete;

    bool init();
#ifndef __EMSCRIPTEN__
    unsigned int render(int width, int height, const Scenario& scenario, const Simulation& simulation,
                        const OrbitCamera& camera, const VisualSettings& settings, int selected_cell,
                        const std::vector<int>& probed_cells);
#endif
    int pick_cell(float x_px, float y_px, int width, int height, const Scenario& scenario,
                  const OrbitCamera& camera, const VisualGeometry* geometry = nullptr,
                  const VisualSettings* settings = nullptr, bool pick_enclosure = false) const;
    // Wall-only picking returns a world-space point on the actual hit surface.
    int pick_case_surface(float x_px, float y_px, int width, int height, const Scenario&, const OrbitCamera&,
                          const VisualGeometry&, Vec3& world_point) const;
    bool pick_horizontal_plane(float x_px, float y_px, int width, int height, const Scenario&,
                               const OrbitCamera&, double z_m, Vec3& world_point) const;
    unsigned int render(int width, int height, const Scenario&, const ThermalMesh&, const VisualFrame&,
                        const VisualGeometry&, const OrbitCamera&, const VisualSettings&, int selected_cell,
                        const std::vector<int>& probes = {}, double animation_time_s = -1);
    void destroy();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace battery
