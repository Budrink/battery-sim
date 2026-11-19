#include "platform/desktop_host.hpp"
#include "viewer/viewer_window.hpp"
#include <GLFW/glfw3.h>
#include "imgui.h"
#include "imgui_internal.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <chrono>
#include <unistd.h>

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
std::string read(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}
struct Temporary {
    std::filesystem::path path;
    Temporary() {
        char name[] = "/tmp/battery-frozen-window-XXXXXX";
        const auto dir = mkdtemp(name);
        if (!dir) throw std::runtime_error("mkdtemp failed");
        path = dir;
    }
    ~Temporary() { std::filesystem::remove_all(path); }
};
}
int main(int argc, char** argv) {
    try {
        Temporary temp;
        battery::ui::DesktopHost main(true);
        main.begin_frame();
        auto* draw = ImGui::GetBackgroundDrawList();
        draw->AddRectFilled({0, 0}, {1600, 1000}, IM_COL32(45, 125, 200, 255));
        draw->AddRectFilled({100, 100}, {400, 400}, IM_COL32(220, 170, 30, 255));
        main.present((temp.path / "original.ppm").string(), true);
        const auto original = read(temp.path / "original.ppm");
        require(main.has_frozen_frame(), "Main frame was not retained");
        const auto frames = ImGui::GetFrameCount();
        {
            battery::ui::DesktopHost editor(true, &main);
            for (int i = 0; i < 5; ++i) {
                editor.begin_frame();
                ImGui::GetBackgroundDrawList()->AddRectFilled({0, 0}, {1440, 1000}, IM_COL32(180, 20, 20, 255));
                editor.present();
                main.activate();
                // Simulate lost window contents, then an expose notification.
                glClearColor(0, 0, 0, 1);
                glClear(GL_COLOR_BUFFER_BIT);
                auto refresh = glfwSetWindowRefreshCallback(main.native_window(), nullptr);
                glfwSetWindowRefreshCallback(main.native_window(), refresh);
                require(refresh != nullptr, "Missing expose callback");
                refresh(main.native_window());
                main.present_frozen((temp.path / "restored.ppm").string());
                require(read(temp.path / "restored.ppm") == original, "Frozen frame changed or became black");
                require(ImGui::GetFrameCount() == frames, "Paused window advanced an ImGui frame");
            }
            glfwSetWindowSize(main.native_window(), 800, 600);
            // X11 acknowledges resize asynchronously, even for hidden windows.
            for (int i = 0; i < 100; ++i) {
                main.poll_events();
                int width = 0, height = 0;
                glfwGetFramebufferSize(main.native_window(), &width, &height);
                if (width == 800 && height == 600) break;
                glfwWaitEventsTimeout(.01);
            }
            main.present_frozen((temp.path / "resized.ppm").string());
            std::ifstream in(temp.path / "resized.ppm", std::ios::binary);
            std::string format;
            int w = 0, h = 0, maximum = 0;
            in >> format >> w >> h >> maximum;
            in.get();
            require(format == "P6" && w == 800 && h == 600, "Frozen resize dimensions wrong");
            in.seekg((h / 2 * w + w / 2) * 3, std::ios::cur);
            unsigned char pixel[3]{};
            in.read(reinterpret_cast<char*>(pixel), 3);
            require(pixel[2] > 180 && pixel[1] > 100, "Resize lost frozen image");
            require(ImGui::GetFrameCount() == frames, "Resize redrew scene instead of cached frame");
        }
        main.begin_frame();
        main.present();
        require(!main.has_frozen_frame(), "Resume retained stale frame");
        if (argc == 2) {
            battery::viewer::Options options;
            options.scenario_path = argv[1];
            options.hidden = true;
            battery::ui::ViewerSession session(options);
            battery::ui::ExperimentEditor editor;
            editor.open = true;
            battery::ui::ViewerWindow viewer(session, editor, true);
            main.begin_frame();
            viewer.draw(0.);
            const auto* scene = ImGui::FindWindowByName("scene");
            require(scene && scene->Active && !scene->DrawList->VtxBuffer.empty(),
                    "Opening editor returned before drawing the scene");
            bool scene_image = false;
            for (const auto& cmd : scene->DrawList->CmdBuffer)
                scene_image |= cmd.GetTexID() != ImGui::GetIO().Fonts->TexID && cmd.ElemCount > 0;
            require(scene_image, "Frozen scene contains no rendered image");
            main.present((temp.path/"before-background.ppm").string(), true);
            require(session.time() == 0. && session.playback.paused, "Editor opening advanced physics");
            editor.open = false;
            require(session.start_recording((temp.path/"background-recording").string()) && session.suspend_tracking(),
                    "Cannot detach UI while recording");
            session.start_background();
            for (int i=0; i<3; ++i) {
                main.begin_frame(); viewer.draw(.1);
                const auto* detached = ImGui::FindWindowByName("background calculation");
                require(detached && detached->Active, "Detached status screen missing");
                require(!ImGui::FindWindowByName("scene")->Active, "Detached UI still draws live scene");
                main.present((temp.path/"background.ppm").string(), false, true);
                const auto before=read(temp.path/"before-background.ppm");
                const auto after=read(temp.path/"background.ppm");
                require(before.size()==after.size() && before.substr(0,before.size()/2)==after.substr(0,after.size()/2),
                        "Background tracking dimmed or replaced the frozen frame");
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            const auto status=session.background_status();
            require(status.time_s>0 && status.recording && status.error.empty(), "Detached UI blocked worker/recording");
            session.resume_tracking();
            main.begin_frame(); viewer.draw(0.);
            require(ImGui::FindWindowByName("scene")->Active && session.frame().time_s==session.time(),
                    "Resume tracking did not restore current scene");
            main.present();
        }
        std::cout << "Frozen frame: exact restoration across contexts; resize; no paused ImGui frames; resume OK\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
