#include "viewer/viewer_window.hpp"
#include "viewer/widgets.hpp"
#include "imgui.h"
#include "misc/cpp/imgui_stdlib.h"
#include <algorithm>
#include <chrono>
#include <filesystem>
namespace battery::ui {
namespace {
std::string new_recording_directory() {
    const auto stamp = std::chrono::system_clock::now().time_since_epoch();
    return (std::filesystem::path("data/recordings") /
        ("experiment-" + std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(stamp).count()))).string();
}
}
void ViewerWindow::draw_background() {
    const auto status = session.background_status();
    const auto size = ImGui::GetIO().DisplaySize;
    const bool failed = !status.error.empty() || !status.recording_error.empty();
    const float height = failed ? 125.f : 90.f;
    ImGui::SetNextWindowPos({0, std::max(0.f, size.y-height)});
    ImGui::SetNextWindowSize({size.x, height});
    ImGui::Begin("background calculation", nullptr, fixed);
    if (ImGui::Button("Resume tracking")) session.resume_tracking();
    ImGui::SameLine();
    ImGui::Text("Frame frozen | %s: %.1f / %.0f s", status.running ? "Computing" : "Stopped / finished", status.time_s, status.duration_s);
    ImGui::TextColored(status.recording ? ImVec4{1,.3f,.25f,1} : ImVec4{.5f,.7f,.7f,1},
                       "%s", status.recording ? "REC - recording continues" : "Recording closed");
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", status.recording_path.c_str());
    if (!status.error.empty()) ImGui::TextWrapped("Calculation: %s", status.error.c_str());
    if (!status.recording_error.empty()) ImGui::TextWrapped("Recording: %s", status.recording_error.c_str());
    ImGui::End();
}
void ViewerWindow::draw_recording() {
    namespace fs = std::filesystem;
    ImGui::BeginDisabled(!session.has_session() || session.recorded());
    if (session.recording()) {
        if (ImGui::Button("Stop recording")) session.stop_recording();
        ImGui::SameLine(); ImGui::TextColored({1,.3f,.25f,1}, "REC");
        ImGui::SameLine(); ImGui::TextDisabled("Keyframes / buffered 30 s");
    } else if (ImGui::Button("Record experiment")) {
        session.start_recording(new_recording_directory());
    }
    ImGui::EndDisabled(); ImGui::SameLine();
    if (ImGui::Button("Open recording...")) {
        recording_browser_open = true;
        recording_input = session.recording_path();
        recording_browser_error.clear();
    }
    if (!session.recording_path().empty()) {
        ImGui::SameLine();
        if (ImGui::Button("Copy recording path")) ImGui::SetClipboardText(session.recording_path().c_str());
    }
    if (session.has_session() && !session.recorded()) {
        ImGui::SameLine();
        ImGui::BeginDisabled(session.time() >= session.duration());
        if (ImGui::Button("Stop tracking")) {
            if (session.recording() || session.start_recording(new_recording_directory()))
                session.suspend_tracking();
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Continue calculation in the background, without rendering.\n"
                              "Recording continues (starts automatically if needed). Auto-pause still applies.");
        ImGui::EndDisabled();
    }
    if (session.recorded()) {
        ImGui::SameLine();
        if (ImGui::Button("New live run")) session.start_live_from_recording();
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Start this experiment from t=0 with its saved parameters.\n"
                              "The recording remains saved.");
        ImGui::SameLine(); ImGui::TextDisabled("Recorded frame %.3f s", session.frame().time_s);
        if (session.approximate_recording()) {
            ImGui::SameLine(); ImGui::TextDisabled("Approximate temperature field");
        }
        if (session.missing_recorded_fractures())
            ImGui::TextColored({1,.65f,.3f,1}, "Legacy recording: rupture pixels were not saved; rupture overlay unavailable.");
        else ImGui::TextDisabled("Recorded rupture pixels preserved");
    }
    if (!session.recording_error().empty())
        ImGui::TextColored({1,.5f,.25f,1}, "%s", session.recording_error().c_str());
    if (!recording_browser_open) return;
    ImGui::SetNextWindowSize({780,420}, ImGuiCond_FirstUseEver);
    ImGui::Begin("Open experiment recording", &recording_browser_open);
    ImGui::TextWrapped("Choose a saved experiment below, or paste a recording folder / manifest.json path.");
    ImGui::SetNextItemWidth(-1);
    ImGui::InputText("##recording-path", &recording_input);
    if (ImGui::Button("Open", {100,0})) {
        if (session.open_recording(recording_input)) {
            editor.try_load(session.source_path());
            recording_browser_open = false;
        }
    }
    ImGui::SameLine();
    if (ImGui::Button("Cancel")) recording_browser_open = false;
    if (!session.recording_error().empty()) ImGui::TextWrapped("%s", session.recording_error().c_str());
    ImGui::Separator();
    ImGui::TextDisabled("Saved experiments in data/recordings (newest first)");
    // Re-scan only on opening or explicit refresh, not every rendered frame.
    if (ImGui::IsWindowAppearing() || ImGui::Button("Refresh list")) {
        recording_entries.clear(); recording_browser_error.clear();
        try {
            if (fs::exists("data/recordings"))
                for (const auto& entry : fs::directory_iterator("data/recordings"))
                    if (entry.is_directory() && fs::exists(entry.path()/"manifest.json"))
                        recording_entries.push_back((entry.path()/"manifest.json").string());
            std::sort(recording_entries.rbegin(), recording_entries.rend());
        } catch (const std::exception& e) { recording_browser_error = e.what(); }
    }
    ImGui::TextWrapped("%s", recording_browser_error.c_str());
    ImGui::BeginChild("recording-list", {0,0}, ImGuiChildFlags_Borders);
    for (const auto& path : recording_entries) {
        const auto label = fs::path(path).parent_path().filename().string();
        if (ImGui::Selectable(label.c_str(), path == recording_input)) recording_input = path;
    }
    ImGui::EndChild(); ImGui::End();
}
} // namespace battery::ui
