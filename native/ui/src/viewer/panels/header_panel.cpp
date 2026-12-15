#include "viewer/viewer_window.hpp"
#include "viewer/widgets.hpp"
#include <algorithm>
#include <filesystem>
namespace battery::ui {
void ViewerWindow::draw_header() {
    const auto& scenario = session.scenario();
    const auto& frame = session.frame();
    const auto& batteries = session.batteries();
    const bool replay = session.recorded();
    const bool in_lifecycle = (state.mode == ViewerMode::LifecycleBms);
    auto& inspector = state.inspector;
    auto& io = ImGui::GetIO();
    const float top = layout.top;
    int reached = 0, spent = 0, holes = 0;
    double tmax = 0, gasmax = 298.15;
    for (int i : batteries) {
        const auto& c = frame.cells[i];
        reached += c.runaway_started_s >= 0;
        spent += c.mode == battery::CellMode::Spent;
        tmax = std::max(tmax, c.temperature_k);
    }
    for (std::size_t i = 0; i < frame.process.channels.size(); ++i)
        if (scenario.gas_channels[i].rupture) {
            const auto& c = frame.process.channels[i];
            holes += c.effective_area_m2 > 0;
        }
    for (const auto& g : frame.process.gas)
        gasmax = std::max(gasmax, g.temperature_k);
    ImGui::SetNextWindowPos({0, 0});
    ImGui::SetNextWindowSize({io.DisplaySize.x, top});
    ImGui::Begin("header", nullptr, fixed);
    ImGui::TextColored({.38f, .90f, .82f, 1}, "BATTERY / SIM");

    // Native mode switcher: [ 3D Thermal Runaway ] | [ Lifecycle & Immersion BMS ]
    ImGui::SameLine(160);
    auto mode_tab = [&](const char* label, ViewerMode target) {
        const bool active = (state.mode == target);
        ImGui::PushStyleColor(ImGuiCol_Button,
                              active ? ImVec4(0.12f, 0.42f, 0.46f, 1.f) : ImVec4(0.10f, 0.16f, 0.21f, 1.f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered,
                              active ? ImVec4(0.15f, 0.48f, 0.52f, 1.f) : ImVec4(0.13f, 0.29f, 0.36f, 1.f));
        if (ImGui::Button(label))
            set_mode(target);
        ImGui::PopStyleColor(2);
    };
    mode_tab("3D Thermal Runaway", ViewerMode::Runaway3D);
    ImGui::SameLine();
    mode_tab("Lifecycle & Immersion BMS", ViewerMode::LifecycleBms);

    ImGui::SameLine();
    if (ImGui::Button("EXPERIMENT EDITOR"))
        editor.show();
    ImGui::SameLine();
    ImGui::Text("%zu CELLS", batteries.size());

    if (in_lifecycle) {
        ImGui::SameLine(std::max(720.f, io.DisplaySize.x - 470.f));
        const bool has_rec = !lifecycle.history().empty() && lifecycle_view_index >= 0;
        if (has_rec) {
            const auto& rec = lifecycle.history()[std::clamp(lifecycle_view_index, 0, int(lifecycle.history().size()) - 1)];
            const ImVec4 col = rec.runaway_triggered ? ImVec4(0.95f, 0.34f, 0.26f, 1.f)
                               : rec.derating_active ? ImVec4(1.00f, 0.67f, 0.30f, 1.f)
                                                     : ImVec4(0.38f, 0.90f, 0.82f, 1.f);
            ImGui::TextColored(col, "CYCLE %d/%d  |  SOH %.1f%%  |  I_BMS %.0f A", rec.cycle,
                               lifecycle_cfg.max_cycles, rec.min_soh_pct, rec.i_charge_a);
        } else {
            ImGui::TextColored({0.38f, 0.90f, 0.82f, 1.f}, "LIFECYCLE & IMMERSION BMS  |  READY");
        }
    } else {
        ImGui::SameLine(std::max(720.f, io.DisplaySize.x - 470.f));
        ImGui::TextColored({1, .67f, .30f, 1}, "R2 %d/%zu   |   SPENT %d   |   OPEN PATCHES %d", reached,
                           batteries.size(), spent, holes);
    }

    if (in_lifecycle) {
        ImGui::TextDisabled("IMMERSION CYCLING & CUSTOM BMS  |  %dS1P  %.1f kWh  %.0f V  |  %s",
                            lifecycle_cfg.series_count, lifecycle.pack_energy_kwh(), lifecycle.pack_nominal_v(),
                            fluid_spec(lifecycle_cfg.fluid).name);
    } else {
        ImGui::TextDisabled("%s  |  T max %.0f C  |  gas %.0f C",
                            !session.has_session() ? "STOPPED / last CPU snapshot" :
                            replay ? "RECORDED / saved trajectory" : "LIVE CUDA / T: trailing 1 s mean",
                            tmax - 273.15, gasmax - 273.15);
        if (replay && ImGui::IsItemHovered())
            ImGui::SetTooltip("%s", session.source_label().c_str());
        else if (!replay && ImGui::IsItemHovered())
            ImGui::SetTooltip("Object and gas temperatures: physical-time average, %.3f / 1 s available.\n"
                              "Detailed solid field remains instantaneous. Physics uses raw energy/state.",
                              frame.temperature_coverage_s);
    }
    ImGui::SameLine(io.DisplaySize.x - 210);
    if (ImGui::SmallButton(inspector ? "Hide controls [Tab]" : "Show controls [Tab]"))
        inspector = !inspector;
    const auto label = replay ? session.source_label()
        : std::filesystem::path(session.source_path()).filename().string() + " / " + scenario.name;
    ImGui::TextDisabled("%s: %s",
                        in_lifecycle ? "Pack stand" :
                        !session.has_session() ? "Stopped snapshot" :
                        replay ? "Recording" : "Running snapshot",
                        label.c_str());
    ImGui::End();
}
} // namespace battery::ui
