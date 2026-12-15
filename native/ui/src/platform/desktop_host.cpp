#include "platform/desktop_host.hpp"
#include <GLFW/glfw3.h>
#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#include "implot.h"
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>
namespace battery::ui {
namespace {
void style() {
    ImGui::StyleColorsDark();
    auto& s = ImGui::GetStyle();
    s.WindowPadding = {16, 14};
    s.ItemSpacing = {8, 9};
    s.FramePadding = {10, 7};
    s.WindowRounding = 0;
    s.FrameRounding = 5;
    s.GrabRounding = 4;
    s.WindowBorderSize = 0;
    s.Colors[ImGuiCol_WindowBg] = {.035f, .046f, .060f, 1};
    s.Colors[ImGuiCol_ChildBg] = {.025f, .033f, .045f, 1};
    s.Colors[ImGuiCol_PopupBg] = {.045f, .062f, .080f, .98f};
    s.Colors[ImGuiCol_Border] = {.13f, .21f, .27f, .70f};
    s.Colors[ImGuiCol_Separator] = {.13f, .21f, .27f, .75f};
    s.Colors[ImGuiCol_FrameBg] = {.08f, .105f, .135f, 1};
    s.Colors[ImGuiCol_FrameBgHovered] = {.11f, .17f, .22f, 1};
    s.Colors[ImGuiCol_FrameBgActive] = {.13f, .24f, .30f, 1};
    s.Colors[ImGuiCol_Button] = {.10f, .16f, .21f, 1};
    s.Colors[ImGuiCol_ButtonHovered] = {.13f, .29f, .36f, 1};
    s.Colors[ImGuiCol_ButtonActive] = {.12f, .42f, .46f, 1};
    s.Colors[ImGuiCol_Header] = {.09f, .15f, .20f, 1};
    s.Colors[ImGuiCol_HeaderHovered] = {.13f, .27f, .34f, 1};
    s.Colors[ImGuiCol_HeaderActive] = {.12f, .40f, .44f, 1};
    s.Colors[ImGuiCol_CheckMark] = {.30f, .88f, .80f, 1};
    s.Colors[ImGuiCol_SliderGrab] = {.30f, .88f, .80f, 1};
    s.Colors[ImGuiCol_SliderGrabActive] = {.44f, .95f, .88f, 1};
    s.Colors[ImGuiCol_ScrollbarBg] = {.025f, .033f, .045f, 1};
    s.Colors[ImGuiCol_ScrollbarGrab] = {.14f, .22f, .28f, 1};
    s.Colors[ImGuiCol_ScrollbarGrabHovered] = {.19f, .32f, .39f, 1};
    s.Colors[ImGuiCol_Text] = {.88f, .92f, .95f, 1};
    s.Colors[ImGuiCol_TextDisabled] = {.46f, .57f, .66f, 1};

    auto& ps = ImPlot::GetStyle();
    ps.Colors[ImPlotCol_FrameBg] = {.035f, .046f, .060f, 1};
    ps.Colors[ImPlotCol_PlotBg] = {.022f, .030f, .040f, 1};
    ps.Colors[ImPlotCol_PlotBorder] = {.13f, .21f, .27f, .85f};
    ps.Colors[ImPlotCol_LegendBg] = {.035f, .050f, .066f, .88f};
    ps.Colors[ImPlotCol_LegendBorder] = {.15f, .24f, .31f, .80f};
    ps.Colors[ImPlotCol_AxisGrid] = {.16f, .24f, .30f, .35f};
    ps.Colors[ImPlotCol_AxisText] = {.62f, .72f, .80f, 1};
    ps.Colors[ImPlotCol_TitleText] = {.84f, .90f, .94f, 1};
}

void screenshot(GLFWwindow* window, const std::string& path) {
    int w, h;
    glfwGetFramebufferSize(window, &w, &h);
    std::vector<unsigned char> pixels(w * h * 3);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadBuffer(GL_BACK);
    glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, pixels.data());
    std::ofstream out(path, std::ios::binary);
    out << "P6\n" << w << " " << h << "\n255\n";
    for (int y = h - 1; y >= 0; --y)
        out.write(reinterpret_cast<const char*>(pixels.data() + y * w * 3), w * 3);
    if (!out)
        throw std::runtime_error("Cannot write screenshot");
}

} // namespace
DesktopHost::DesktopHost(bool hidden, DesktopHost* parent) : parent_(parent), hidden_(hidden) {
    try {
        glfwSetErrorCallback(
            [](int code, const char* msg) { std::fprintf(stderr, "GLFW %d: %s\n", code, msg); });
        if (!parent_ && !glfwInit())
            throw std::runtime_error("GLFW initialization failed");
        glfw_ready_ = !parent_;
        glfwDefaultWindowHints();
        // Stable desktop identity, shared by the viewer and editor. Window
        // titles are presentation text and cannot distinguish pinned fixtures.
        const char* desktop_id = std::getenv("BATTERY_DESKTOP_ID");
        if (!desktop_id || !*desktop_id) desktop_id = "battery-sim-laboratory";
        glfwWindowHintString(GLFW_X11_CLASS_NAME, desktop_id);
        glfwWindowHintString(GLFW_X11_INSTANCE_NAME, desktop_id);
#ifdef GLFW_WAYLAND_APP_ID
        glfwWindowHintString(GLFW_WAYLAND_APP_ID, desktop_id);
#endif
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
        if (hidden || parent_)
            glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
        window_ = glfwCreateWindow(
            parent_ ? 1440 : 1600, 1000,
            parent_ ? "BatterySim | Experiment editor" : "BatterySim | Virtual laboratory", nullptr, nullptr);
        if (!window_)
            throw std::runtime_error("Cannot create OpenGL window");
        glfwMakeContextCurrent(window_);
        glfwSetWindowSizeLimits(window_, 720, 540, GLFW_DONT_CARE, GLFW_DONT_CARE);
        glfwSwapInterval(parent_ ? 0 : 1); // only one vsync wait per application frame
        IMGUI_CHECKVERSION();
        imgui_ = ImGui::CreateContext();
        ImGui::SetCurrentContext(imgui_);
        ImGui::GetIO().ConfigWindowsMoveFromTitleBarOnly = true;
        implot_ = ImPlot::CreateContext();
        ImPlot::SetCurrentContext(implot_);
        contexts_ready_ = true;
        style();
        ImGui::GetIO().IniFilename = nullptr;
        const char* font = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf";
        if (std::filesystem::exists(font))
            ImGui::GetIO().Fonts->AddFontFromFileTTF(font, 16);
        // GLFW polls all windows together. Route each event to its owning ImGui
        // context; backend auto-callbacks assume one current context and cannot do this.
        glfw_backend_ = ImGui_ImplGlfw_InitForOpenGL(window_, false);
        if (!glfw_backend_)
            throw std::runtime_error("Cannot initialize ImGui GLFW backend");
        gl_backend_ = ImGui_ImplOpenGL3_Init("#version 330");
        if (!gl_backend_)
            throw std::runtime_error("Cannot initialize ImGui OpenGL backend");
        install_input_callbacks();

    } catch (...) {
        close();
        throw;
    }
}
DesktopHost::~DesktopHost() {
    close();
}
void DesktopHost::close() {
    activate();
    if (frozen_fbo_) glDeleteFramebuffers(1, &frozen_fbo_);
    if (frozen_color_) glDeleteRenderbuffers(1, &frozen_color_);
    if (gl_backend_)
        ImGui_ImplOpenGL3_Shutdown();
    if (glfw_backend_)
        ImGui_ImplGlfw_Shutdown();
    if (contexts_ready_) {
        ImPlot::DestroyContext();
        ImGui::DestroyContext();
    }
    if (window_)
        glfwDestroyWindow(window_);
    if (glfw_ready_)
        glfwTerminate();
    if (parent_)
        parent_->activate();
}
bool DesktopHost::should_close() const {
    return glfwWindowShouldClose(window_);
}
void DesktopHost::poll_events() {
    glfwPollEvents();
    activate();
}
void DesktopHost::discard_input() {
    activate();
    auto& io = ImGui::GetIO();
    io.ClearEventsQueue();
    io.ClearInputKeys();
    io.ClearInputMouse();
}
void DesktopHost::begin_frame() {
    activate();
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
}
void DesktopHost::present(const std::string& capture, bool retain_frame) {
    present(capture, retain_frame, false);
}
void DesktopHost::present(const std::string& capture, bool retain_frame, bool frozen_background) {
    activate();
    ImGui::Render();
    int width, height;
    glfwGetFramebufferSize(window_, &width, &height);
    glViewport(0, 0, width, height);
    glClearColor(.02f, .025f, .035f, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    if (frozen_background && frozen_valid_ && width > 0 && height > 0)
        restore_frozen_buffer(width, height);
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
    if (!frozen_background) {
        frozen_valid_ = false;
        if (retain_frame && width > 0 && height > 0) retain_back_buffer(width, height);
    }
    if (!capture.empty())
        screenshot(window_, capture);
    glfwSwapBuffers(window_);
}
void DesktopHost::retain_back_buffer(int width, int height) {
    glDisable(GL_SCISSOR_TEST);
    if (!frozen_fbo_) glGenFramebuffers(1, &frozen_fbo_);
    if (!frozen_color_) glGenRenderbuffers(1, &frozen_color_);
    glBindRenderbuffer(GL_RENDERBUFFER, frozen_color_);
    if (width != frozen_width_ || height != frozen_height_)
        glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, width, height);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, frozen_fbo_);
    glFramebufferRenderbuffer(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, frozen_color_);
    if (glCheckFramebufferStatus(GL_DRAW_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        throw std::runtime_error("Cannot retain the paused viewer frame");
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    glReadBuffer(GL_BACK);
    glBlitFramebuffer(0, 0, width, height, 0, 0, width, height, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glBindRenderbuffer(GL_RENDERBUFFER, 0);
    frozen_width_ = width; frozen_height_ = height;
    frozen_valid_ = true; frozen_dirty_ = false;
}
void DesktopHost::restore_frozen_buffer(int width, int height) {
    glDisable(GL_SCISSOR_TEST);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, frozen_fbo_);
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
    glDrawBuffer(GL_BACK);
    glBlitFramebuffer(0, 0, frozen_width_, frozen_height_, 0, 0, width, height, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}
void DesktopHost::present_frozen(const std::string& capture) {
    if (!frozen_valid_ || (!frozen_dirty_ && capture.empty())) return;
    activate();
    int width, height;
    glfwGetFramebufferSize(window_, &width, &height);
    if (width <= 0 || height <= 0) return;
    // Repaint only on expose/resize. No ImGui frame, CUDA work or CPU readback.
    restore_frozen_buffer(width, height);
    if (!capture.empty()) screenshot(window_, capture);
    glfwSwapBuffers(window_);
    frozen_dirty_ = false;
}
void DesktopHost::activate() {
    if (window_)
        glfwMakeContextCurrent(window_);
    ImGui::SetCurrentContext(imgui_);
    ImPlot::SetCurrentContext(implot_);
}
void DesktopHost::show() {
    glfwSetWindowShouldClose(window_, GLFW_FALSE);
    if (!hidden_)
        glfwShowWindow(window_);
}
void DesktopHost::hide() {
    glfwHideWindow(window_);
}
void DesktopHost::focus() {
    if (!hidden_)
        glfwFocusWindow(window_);
}
void DesktopHost::route_input(GLFWwindow* window) {
    const auto* host = static_cast<DesktopHost*>(glfwGetWindowUserPointer(window));
    ImGui::SetCurrentContext(host->imgui_);
}
void DesktopHost::install_input_callbacks() {
    glfwSetWindowUserPointer(window_, this);
    glfwSetWindowRefreshCallback(window_, [](GLFWwindow* w) {
        static_cast<DesktopHost*>(glfwGetWindowUserPointer(w))->frozen_dirty_ = true;
    });
    glfwSetFramebufferSizeCallback(window_, [](GLFWwindow* w, int, int) {
        static_cast<DesktopHost*>(glfwGetWindowUserPointer(w))->frozen_dirty_ = true;
    });
    glfwSetWindowFocusCallback(window_, [](GLFWwindow* w, int v) {
        route_input(w);
        ImGui_ImplGlfw_WindowFocusCallback(w, v);
    });
    glfwSetCursorEnterCallback(window_, [](GLFWwindow* w, int v) {
        route_input(w);
        ImGui_ImplGlfw_CursorEnterCallback(w, v);
    });
    glfwSetCursorPosCallback(window_, [](GLFWwindow* w, double x, double y) {
        route_input(w);
        ImGui_ImplGlfw_CursorPosCallback(w, x, y);
    });
    glfwSetMouseButtonCallback(window_, [](GLFWwindow* w, int b, int a, int m) {
        route_input(w);
        ImGui_ImplGlfw_MouseButtonCallback(w, b, a, m);
    });
    glfwSetScrollCallback(window_, [](GLFWwindow* w, double x, double y) {
        route_input(w);
        ImGui_ImplGlfw_ScrollCallback(w, x, y);
    });
    glfwSetKeyCallback(window_, [](GLFWwindow* w, int k, int s, int a, int m) {
        route_input(w);
        ImGui_ImplGlfw_KeyCallback(w, k, s, a, m);
    });
    glfwSetCharCallback(window_, [](GLFWwindow* w, unsigned c) {
        route_input(w);
        ImGui_ImplGlfw_CharCallback(w, c);
    });
}
} // namespace battery::ui
