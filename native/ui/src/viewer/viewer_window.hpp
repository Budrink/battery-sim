#pragma once
#include "battery_ui/viewer_session.hpp"
#include "battery_ui/experiment_editor.hpp"
#include "battery_ui/lifecycle_engine.hpp"
#include "battery_native/render/renderer.hpp"
#include <imgui.h>
#include <string>
#include <vector>

namespace battery::ui {
enum class ViewerMode { Runaway3D = 0, LifecycleBms = 1 };

// Presentation-only state: selection, camera, layers and cached texture.
// No solver ownership and no physical-step logic here.
struct ViewerState {
    VisualSettings visual;
    OrbitCamera orbit, initial_camera;
    bool inspector = true, auto_orbit = false;
    int selected = 0;
    ViewerMode mode = ViewerMode::Runaway3D;
    float saved_runaway_tmin_k = 298.15f;
    float saved_runaway_tmax_k = 1273.15f;
    bool saved_show_gas = true;
};
struct ViewerLayout {
    float side = 310, top = 100, bottom = 200;
};
class ViewerWindow {
  public:
    ViewerWindow(ViewerSession&, ExperimentEditor&, bool verify_gl = false, bool start_lifecycle = false,
                 bool start_playing = false);
    ~ViewerWindow();
    ViewerWindow(const ViewerWindow&) = delete;
    ViewerWindow& operator=(const ViewerWindow&) = delete;
    void draw(double wall_dt);
    void draw_background();
    void new_snapshot();

  private:
    void draw_header();
    void draw_inspector();
    void draw_scene();
    void draw_transport();
    void draw_recording();

    // Native Lifecycle & Immersion BMS mode
    void set_mode(ViewerMode next);
    void sync_lifecycle_from_enclosure();
    void ensure_lifecycle_bound();
    void restore_clean_lifecycle_session();
    void reset_lifecycle_view(bool randomize_seed = true);
    void apply_lifecycle_frame(int index);
    void escalate_lifecycle_to_3d(int index);
    void load_demo_15s1p_pack();
    void load_demo_4x4_pack();
    void draw_lifecycle_controls();
    void draw_lifecycle_charts();
    void draw_lifecycle_hud(ImVec2 origin, ImVec2 size);

    bool recording_browser_open = false;
    std::string recording_input, recording_browser_error;
    std::vector<std::string> recording_entries;

    LifecycleEngine lifecycle;
    LifecycleTestConfig lifecycle_cfg;
    bool lifecycle_running = false;
    int lifecycle_view_index = -1;
    int lifecycle_rendered_index = -1;
    float lifecycle_speed_cps = 120.f;
    double lifecycle_step_accum = 0.;
    int lifecycle_active_preset = 0;
    bool lifecycle_session_escalated = false;
    nlohmann::json lifecycle_clean_document;
    std::string lifecycle_csv_path = "bms_derating_curve.csv";
    std::string lifecycle_status_msg;
    int lifecycle_batch_runs = 50;
    std::string lifecycle_batch_summary;
    std::uint64_t lifecycle_batch_worst_seed = 0;

    ViewerSession& session;
    ExperimentEditor& editor;
    ViewerState state;
    ViewerLayout layout;
    SceneRenderer renderer;
    bool hidden;
    std::size_t rendered_generation = 0;
    unsigned scene_texture = 0;
    int rendered_w = 0, rendered_h = 0, rendered_selected = -1;
    double rendered_time = -1;
    double animation_time = 0, rendered_animation_time = -1, last_scene_wall_time = -1;
    OrbitCamera rendered_camera;
    VisualSettings rendered_settings;
};
} // namespace battery::ui
