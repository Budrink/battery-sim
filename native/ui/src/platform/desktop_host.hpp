#pragma once
#include <string>
struct GLFWwindow;
struct ImGuiContext;
struct ImPlotContext;
namespace battery::ui {
// Owns GLFW/ImGui/ImPlot lifetime. Declared before renderers so their GPU
// resources are released while the graphics context is still alive.
class DesktopHost {
  public:
    explicit DesktopHost(bool hidden, DesktopHost* parent = nullptr);
    ~DesktopHost();
    DesktopHost(const DesktopHost&) = delete;
    DesktopHost& operator=(const DesktopHost&) = delete;
    bool should_close() const;
    void poll_events();
    void discard_input(); // suspended viewer must not replay queued clicks on return
    void begin_frame();
    void present(const std::string& screenshot_path = {}, bool retain_frame = false);
    void present(const std::string& screenshot_path, bool retain_frame, bool frozen_background);
    bool has_frozen_frame() const { return frozen_valid_; }
    void present_frozen(const std::string& screenshot_path = {});
    void activate();
    void show();
    void hide();
    void focus();
    GLFWwindow* native_window() const {
        return window_;
    }

  private:
    void close();
    void install_input_callbacks();
    void retain_back_buffer(int width, int height);
    void restore_frozen_buffer(int width, int height);
    static void route_input(GLFWwindow*);
    GLFWwindow* window_ = nullptr;
    ImGuiContext* imgui_ = nullptr;
    ImPlotContext* implot_ = nullptr;
    DesktopHost* parent_ = nullptr;
    bool hidden_ = false;
    unsigned frozen_fbo_ = 0, frozen_color_ = 0;
    int frozen_width_ = 0, frozen_height_ = 0;
    bool frozen_valid_ = false, frozen_dirty_ = false;
    bool glfw_ready_ = false, contexts_ready_ = false, glfw_backend_ = false, gl_backend_ = false;
};
} // namespace battery::ui
