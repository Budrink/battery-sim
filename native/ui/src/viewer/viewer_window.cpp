#include "viewer/viewer_window.hpp"
#include "battery_native/contracts/enclosure_medium.hpp"
#include "battery_ui/initial_frame.hpp"
#include "imgui.h"
#include <algorithm>
namespace battery::ui {
ViewerWindow::ViewerWindow(ViewerSession& session, ExperimentEditor& editor, bool verify_gl, bool start_lifecycle,
                           bool start_playing)
    : session(session), editor(editor), hidden(verify_gl) {
    auto& visual = state.visual;
    visual.temperature_min_k = 298.15f;
    visual.temperature_max_k = 1273.15f;
    visual.field_opacity = .82f;
    visual.shell_opacity = .035f;
    visual.show_interfaces = false;
    visual.gas_opacity = .24f;
    visual.battery_surface_opacity = .90f;
    auto& orbit = state.orbit;
    const bool large_pack = session.source_path().find("pack-15s1p-lfp-314ah") != std::string::npos;
    sync_lifecycle_from_enclosure();
    orbit.yaw = large_pack ? -.68f : -.87f;
    orbit.pitch = large_pack ? .56f : .60f;
    orbit.distance = large_pack ? 1.32f : .98f;
    state.initial_camera = orbit;

    state.selected = session.batteries().front();
    if (!renderer.init())
        throw std::runtime_error("Renderer initialization failed");
    if (start_lifecycle) {
        set_mode(ViewerMode::LifecycleBms);
        if (start_playing) {
            lifecycle_running = true;
            lifecycle_speed_cps = 350.f;
        }
    }
}
ViewerWindow::~ViewerWindow() {
    renderer.destroy();
}
void ViewerWindow::set_mode(ViewerMode next) {
    if (state.mode == next) return;
    if (next == ViewerMode::LifecycleBms) {
        state.saved_runaway_tmin_k = state.visual.temperature_min_k;
        state.saved_runaway_tmax_k = state.visual.temperature_max_k;
        state.saved_show_gas = state.visual.show_gas;
        session.playback.paused = true;
        state.mode = ViewerMode::LifecycleBms;
        if (lifecycle_session_escalated) {
            restore_clean_lifecycle_session();
            reset_lifecycle_view(/*randomize_seed=*/false);
            return;
        }
        ensure_lifecycle_bound();
        state.visual.temperature_min_k = 273.15f + 18.f;
        state.visual.temperature_max_k = 273.15f + 65.f;
        state.visual.show_gas = true;
        if (!lifecycle.history().empty()) {
            apply_lifecycle_frame(lifecycle_view_index >= 0 ? lifecycle_view_index
                                                            : int(lifecycle.history().size()) - 1);
        } else {
            reset_lifecycle_view(/*randomize_seed=*/false);
        }
    } else {
        lifecycle_running = false;
        state.mode = ViewerMode::Runaway3D;
        state.visual.temperature_min_k = state.saved_runaway_tmin_k;
        state.visual.temperature_max_k = state.saved_runaway_tmax_k;
        state.visual.show_gas = state.saved_show_gas;
        // If started in --lifecycle preview mode without CUDA solver, initialize a paused snapshot
        if (!session.has_session() && !session.document().is_null()) {
            if (session.start_snapshot(session.document())) {
                session.playback.paused = true;
                new_snapshot();
            }
        }
        rendered_time = -1;
    }
}
void ViewerWindow::new_snapshot() {
    rendered_generation = session.generation();
    renderer.destroy();
    if (!renderer.init())
        throw std::runtime_error("Cannot restart scene renderer");
    state.selected = session.batteries().front();
    scene_texture = 0;
    rendered_time = -1;
    animation_time = 0;
    rendered_animation_time = -1;
    last_scene_wall_time = -1;
    lifecycle_running = false;
    lifecycle_session_escalated = false;
    lifecycle_clean_document = nlohmann::json{};
    sync_lifecycle_from_enclosure();
    lifecycle.bind_scenario(session.scenario(), session.mesh(), lifecycle_cfg);
    lifecycle_view_index = -1;
    lifecycle_rendered_index = -1;
    lifecycle_step_accum = 0.;
}
void ViewerWindow::draw(double wall_dt) {
    if (session.tracking_suspended()) { draw_background(); return; }
    if (rendered_generation != session.generation()) new_snapshot();
    const bool in_lifecycle = (state.mode == ViewerMode::LifecycleBms);

    if (in_lifecycle) {
        session.playback.paused = true;
        // Keep 3D cavity medium & flow visual synced with current cooling config & telemetry
        const auto fspec = fluid_spec(lifecycle_cfg.fluid);
        const bool is_liq = lifecycle_cfg.use_custom_medium ? lifecycle_cfg.medium_spec.is_liquid()
                                                            : (lifecycle_cfg.fluid != FluidPreset::AirOnly);
        state.visual.immersion_is_liquid = is_liq;
        state.visual.show_immersion_flow = is_liq || (lifecycle_cfg.flow_rate_l_min > 0.05f);
        state.visual.immersion_flow_l_min = lifecycle_cfg.flow_rate_l_min;
        state.visual.immersion_flow_dir = {float(lifecycle_cfg.flow_dir[0]), float(lifecycle_cfg.flow_dir[1]),
                                           float(lifecycle_cfg.flow_dir[2])};
        if (lifecycle_cfg.use_custom_medium)
            state.visual.immersion_tint_rgb = lifecycle_cfg.medium_spec.tint_rgb;
        else
            state.visual.immersion_tint_rgb = {fspec.tint_rgb[0], fspec.tint_rgb[1], fspec.tint_rgb[2]};
        if (!lifecycle.history().empty() && lifecycle_view_index >= 0) {
            const auto& rec = lifecycle.history()[std::clamp(lifecycle_view_index, 0, int(lifecycle.history().size()) - 1)];
            state.visual.immersion_inlet_k = 273.15f + rec.t_fluid_in_c;
            state.visual.immersion_outlet_k = 273.15f + rec.t_fluid_out_c;
        } else {
            state.visual.immersion_inlet_k = 273.15f + lifecycle_cfg.inlet_temp_c;
            state.visual.immersion_outlet_k = 273.15f + lifecycle_cfg.inlet_temp_c + 2.5f;
        }
        // Advance animations only while lifecycle playback is actively running
        if (!editor.open && lifecycle_running)
            animation_time += wall_dt;

        if (lifecycle_running && !editor.open) {
            ensure_lifecycle_bound();
            lifecycle_step_accum += wall_dt * double(lifecycle_speed_cps);
            int steps_to_run = std::min(60, int(lifecycle_step_accum));
            if (steps_to_run > 0) {
                lifecycle_step_accum -= double(steps_to_run);
                for (int s = 0; s < steps_to_run; ++s) {
                    if (!lifecycle.step_cycle(lifecycle_cfg)) {
                        lifecycle_running = false;
                        break;
                    }
                }
                if (!lifecycle.history().empty()) {
                    apply_lifecycle_frame(int(lifecycle.history().size()) - 1);
                }
                if (lifecycle.runaway_triggered()) {
                    lifecycle_running = false;
                    if (lifecycle_cfg.auto_escalate_to_3d) {
                        escalate_lifecycle_to_3d(int(lifecycle.history().size()) - 1);
                        return;
                    }
                }
            }
        }
    } else if (!editor.open && !session.playback.paused) {
        animation_time += wall_dt;
    }

    if (state.auto_orbit)
        state.orbit.yaw += float(wall_dt * .10);
    auto& io = ImGui::GetIO();
    if (!io.WantTextInput && ImGui::IsKeyPressed(ImGuiKey_Space)) {
        if (in_lifecycle) {
            if (!lifecycle_running && lifecycle.finished(lifecycle_cfg)) {
                reset_lifecycle_view(/*randomize_seed=*/true);
                lifecycle_running = true;
            } else {
                lifecycle_running = !lifecycle_running;
            }
        } else if (session.has_session())
            session.playback.paused = !session.playback.paused;
    }

    layout.side = state.inspector ? (in_lifecycle ? 360.f : 310.f) : 0.f;
    layout.bottom = in_lifecycle ? 275.f : 200.f;
    draw_header();
    if (editor.open)
        session.pause_for_editor();
    // Complete the opening frame before DesktopHost freezes it. Returning here
    // leaves only the header over a cleared buffer (also on startup --editor).
    ImGui::BeginDisabled(editor.open);
    if (ImGui::IsKeyPressed(ImGuiKey_Tab))
        state.inspector = !state.inspector;
    if (state.inspector) {
        if (in_lifecycle)
            draw_lifecycle_controls();
        else
            draw_inspector();
    }
    draw_scene();
    if (in_lifecycle)
        draw_lifecycle_charts();
    else
        draw_transport();
    ImGui::EndDisabled();
}
} // namespace battery::ui
