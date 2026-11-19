#pragma once
#include "battery_ui/viewer_session.hpp"
#include "battery_ui/experiment_editor.hpp"
#include "battery_native/render/renderer.hpp"
namespace battery::ui {
// Presentation-only state: selection, camera, layers and cached texture.
// No solver ownership and no physical-step logic here.
struct ViewerState {
    VisualSettings visual;
    OrbitCamera orbit, initial_camera;
    bool inspector = true, auto_orbit = false;
    int selected = 0;
};
struct ViewerLayout {
    float side = 310, top = 100, bottom = 200;
};
class ViewerWindow {
  public:
    ViewerWindow(ViewerSession&, ExperimentEditor&, bool verify_gl = false);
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
    bool recording_browser_open = false;
    std::string recording_input, recording_browser_error;
    std::vector<std::string> recording_entries;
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
