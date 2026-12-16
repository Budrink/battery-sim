#include "viewer/viewer_window.hpp"
#include "viewer/widgets.hpp"
#include "battery_native/contracts/enclosure_medium.hpp"
#include "battery_ui/initial_frame.hpp"
#include "implot.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>

namespace battery::ui {
namespace {

constexpr const char* kDemoPackPath = "examples/contracts/demos/pack-15s1p-lfp-314ah-immersion.json";
constexpr const char* kDemo4x4Path = "examples/contracts/demos/demo-4x4-ev-module-immersion.json";

std::vector<DeratingPoint> default_derating_curve() {
    return {{0.f, 0.45f}, {10.f, 1.00f}, {42.f, 1.00f}, {50.f, 0.55f}, {56.f, 0.20f}, {60.f, 0.00f}};
}

std::string resolve_repo_path(const char* rel) {
    if (std::filesystem::exists(rel)) return rel;
    const auto parent = std::filesystem::path("..") / rel;
    if (std::filesystem::exists(parent)) return parent.string();
    return rel;
}

std::string resolve_demo_pack_path() {
    return resolve_repo_path(kDemoPackPath);
}

void draw_section_label(const char* title) {
    ImGui::Spacing();
    ImGui::TextColored({0.38f, 0.90f, 0.82f, 1.f}, "%s", title);
    ImGui::Separator();
}

} // namespace

void ViewerWindow::sync_lifecycle_from_enclosure() {
    if (session.document().is_null())
        return;
    const std::string cid = primary_enclosure_id(session.document());
    if (cid.empty()) {
        state.visual.show_immersion_flow = false;
        state.visual.immersion_flow_l_min = 0.f;
        return;
    }
    const auto flow = analyze_enclosure_flow(session.document(), cid);
    LifecycleSolver::apply_enclosure_flow(flow, lifecycle_cfg);
    state.visual.immersion_is_liquid = flow.medium.is_liquid();
    state.visual.show_immersion_flow =
        flow.medium.is_liquid() || (flow.forced_active && flow.effective_flow_l_min > 0.05);
    state.visual.immersion_flow_l_min = flow.forced_active ? float(flow.effective_flow_l_min) : 0.f;
    state.visual.immersion_tint_rgb = flow.medium.tint_rgb;
    state.visual.immersion_flow_dir = {float(flow.flow_dir[0]), float(flow.flow_dir[1]), float(flow.flow_dir[2])};
    state.visual.immersion_inlet_k = float(flow.inlet_temperature_k);
    state.visual.immersion_outlet_k = float(flow.inlet_temperature_k + 2.5);
}

void ViewerWindow::ensure_lifecycle_bound() {
    if (!lifecycle.ready()) {
        sync_lifecycle_from_enclosure();
        lifecycle.bind_scenario(session.scenario(), session.mesh(), lifecycle_cfg);
        lifecycle_view_index = -1;
        lifecycle_rendered_index = -1;
        lifecycle_step_accum = 0.;
    }
}

void ViewerWindow::apply_lifecycle_frame(int index) {
    if (lifecycle.history().empty()) return;
    const int clamped = std::clamp(index, 0, static_cast<int>(lifecycle.history().size()) - 1);
    VisualFrame frame = session.frame();
    lifecycle.build_3d_visual_frame(clamped, session.scenario(), session.mesh(), lifecycle_cfg, frame);
    session.apply_external_frame(frame);
    lifecycle_view_index = clamped;
    lifecycle_rendered_index = clamped;
    rendered_time = -1.; // force 3D texture refresh for new cycle

    // Adaptive temperature scale during cycling so immersion fluid & intra-pack gradients are vivid
    const auto& rec = lifecycle.history()[clamped];
    const float min_c = std::min({18.f, rec.t_fluid_in_c - 3.f, lifecycle_cfg.inlet_temp_c - 2.f});
    const float max_c = std::max({62.f, rec.t_max_c + 6.f, lifecycle_cfg.bms_cutoff_c + 5.f});
    state.visual.temperature_min_k = 273.15f + min_c;
    state.visual.temperature_max_k = 273.15f + max_c;
}

void ViewerWindow::restore_clean_lifecycle_session() {
    if (!lifecycle_session_escalated) return;
    bool restored = false;
    if (!lifecycle_clean_document.is_null())
        restored = session.load_preview_document(lifecycle_clean_document);
    else if (!session.source_path().empty())
        restored = session.load_scenario_file(session.source_path(), /*preview_only=*/true);
    if (restored) {
        rendered_generation = session.generation();
        renderer.destroy();
        if (!renderer.init())
            throw std::runtime_error("Cannot restart scene renderer");
        state.selected = session.batteries().front();
        scene_texture = 0;
        rendered_time = -1.;
        rendered_animation_time = -1.;
        last_scene_wall_time = -1.;
    }
    lifecycle_session_escalated = false;
}

void ViewerWindow::reset_lifecycle_view(bool randomize_seed) {
    lifecycle_running = false;
    restore_clean_lifecycle_session();
    if (randomize_seed) lifecycle.randomize_seed();
    lifecycle.reset(session.scenario(), session.mesh(), lifecycle_cfg);
    lifecycle_view_index = -1;
    lifecycle_rendered_index = -1;
    lifecycle_step_accum = 0.;

    auto clean_frame = initial_preview_frame(session.scenario(), session.mesh());
    const float t0_k = 273.15f + lifecycle_cfg.inlet_temp_c;
    for (auto& s : clean_frame.samples) s = {t0_k, 0.f, 0.f, 0.f};
    for (auto& c : clean_frame.cells) {
        c.temperature_k = c.min_temperature_k = c.max_temperature_k = t0_k;
        c.max_damage = 0.;
        c.mode = CellMode::Healthy;
    }
    for (auto& g : clean_frame.process.gas) g.temperature_k = t0_k;
    clean_frame.process.fracture_pixels.clear();
    clean_frame.process.channels.assign(session.scenario().gas_channels.size(), GasChannelState{});
    session.apply_external_frame(clean_frame);
    state.visual.temperature_min_k = 273.15f + std::min(18.f, lifecycle_cfg.inlet_temp_c - 3.f);
    state.visual.temperature_max_k = 273.15f + std::max(65.f, lifecycle_cfg.bms_cutoff_c + 5.f);
    state.visual.show_gas = true;
    rendered_time = -1.;
}

void ViewerWindow::escalate_lifecycle_to_3d(int index) {
    ensure_lifecycle_bound();
    if (lifecycle.history().empty()) {
        lifecycle.step_cycle(lifecycle_cfg);
        index = 0;
    }
    const int clamped = std::clamp(index, 0, static_cast<int>(lifecycle.history().size()) - 1);
    const nlohmann::json clean_doc = lifecycle_session_escalated ? lifecycle_clean_document : session.document();
    const auto escalated_doc =
        lifecycle.build_3d_escalation_document(clean_doc, clamped, lifecycle_cfg, session.source_path());
    lifecycle_running = false;
    if (session.start_snapshot(escalated_doc)) {
        new_snapshot();
        lifecycle_clean_document = clean_doc;
        lifecycle_session_escalated = true;
        state.mode = ViewerMode::Runaway3D;
        state.visual.temperature_min_k = 293.15f;
        state.visual.temperature_max_k = 923.15f; // 650 C ceiling: LFP/NMC runaway and flames render vividly
        state.visual.show_gas = true;
        state.visual.show_combustion = true;
        const bool is_liq = lifecycle_cfg.use_custom_medium ? lifecycle_cfg.medium_spec.is_liquid()
                                                            : (lifecycle_cfg.fluid != FluidPreset::AirOnly);
        state.visual.immersion_is_liquid = is_liq;
        state.visual.show_immersion_flow = is_liq;
        session.playback.paused = false;
        lifecycle_status_msg = is_liq
            ? "3D CUDA active (Immersed Dielectric Fluid — testing containment)."
            : "3D CUDA active (Drained Air 23% O2 — testing fire & thermal cascade!).";
    } else {
        lifecycle_status_msg = "3D escalation error: " + session.error();
    }
}

void ViewerWindow::load_demo_15s1p_pack() {
    const std::string path = resolve_demo_pack_path();
    lifecycle_running = false;
    lifecycle_session_escalated = false;
    lifecycle_batch_summary.clear();
    if (session.load_scenario_file(path, /*preview_only=*/true)) {
        new_snapshot();
        editor.try_load(path);
        state.orbit.yaw = -0.68f;
        state.orbit.pitch = 0.56f;
        state.orbit.distance = 1.32f;
        state.initial_camera = state.orbit;
        lifecycle_cfg = LifecycleTestConfig{};
        sync_lifecycle_from_enclosure();
        lifecycle.bind_scenario(session.scenario(), session.mesh(), lifecycle_cfg);
        reset_lifecycle_view(/*randomize_seed=*/false);
        lifecycle_active_preset = 0;
        lifecycle_status_msg = "Loaded 15S1P LFP 314Ah Immersion Pack (15.1 kWh, 48 V).";
    } else {
        lifecycle_status_msg = "Cannot load demo pack (" + path + "): " + session.error();
    }
}

void ViewerWindow::load_demo_4x4_pack() {
    const std::string path = resolve_repo_path(kDemo4x4Path);
    lifecycle_running = false;
    lifecycle_session_escalated = false;
    lifecycle_batch_summary.clear();
    if (session.load_scenario_file(path, /*preview_only=*/true)) {
        new_snapshot();
        editor.try_load(path);
        state.orbit.yaw = -0.78f;
        state.orbit.pitch = 0.48f;
        state.orbit.distance = 0.34f;
        state.initial_camera = state.orbit;
        lifecycle_cfg = LifecycleTestConfig{};
        sync_lifecycle_from_enclosure();
        lifecycle_cfg.max_cycles = 1500;
        lifecycle.bind_scenario(session.scenario(), session.mesh(), lifecycle_cfg);
        reset_lifecycle_view(/*randomize_seed=*/false);
        lifecycle_active_preset = 0;
        lifecycle_status_msg = "Loaded 4x4 EV Module (16x NCR18650B, Immersion / Air Demo).";
    } else {
        lifecycle_status_msg = "Cannot load 4x4 demo pack (" + path + "): " + session.error();
    }
}

void ViewerWindow::draw_lifecycle_controls() {
    ensure_lifecycle_bound();
    auto& io = ImGui::GetIO();
    const float side = layout.side;
    const float top = layout.top;
    const float bottom = layout.bottom;
    ImGui::SetNextWindowPos({0, top});
    ImGui::SetNextWindowSize({side, io.DisplaySize.y - top - bottom});
    ImGui::Begin("lifecycle_controls", nullptr, fixed);

    // --- Pack Summary & 1-Click 2-Pack Demo Switcher ---
    const bool is_15s_pack = session.source_path().find("pack-15s1p-lfp-314ah") != std::string::npos;
    const bool is_4x4_pack = session.source_path().find("demo-4x4-ev-module") != std::string::npos;
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.025f, 0.033f, 0.045f, 1.0f));
    ImGui::BeginChild("pack_card", {0, 88.f}, true, ImGuiWindowFlags_NoScrollbar);
    ImGui::TextColored({0.88f, 0.92f, 0.95f, 1.f}, "%d Cells  |  %.2f kWh  |  %.0f V",
                       lifecycle_cfg.series_count, lifecycle.pack_energy_kwh(), lifecycle.pack_nominal_v());
    ImGui::TextDisabled("%.1f Ah/cell  |  %s", lifecycle.cell_capacity_ah(),
                        fluid_spec(lifecycle_cfg.fluid).name);
    ImGui::Spacing();
    const float sw_w = (side - 38.f) * 0.5f;
    ImGui::PushStyleColor(ImGuiCol_Button, is_4x4_pack ? ImVec4(0.12f, 0.42f, 0.46f, 1.f) : ImVec4(0.10f, 0.16f, 0.21f, 1.f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.16f, 0.52f, 0.56f, 1.f));
    if (ImGui::Button("4x4 EV (16x 18650)", {sw_w, 24.f}))
        load_demo_4x4_pack();
    ImGui::PopStyleColor(2);
    ImGui::SameLine();
    ImGui::PushStyleColor(ImGuiCol_Button, is_15s_pack ? ImVec4(0.12f, 0.42f, 0.46f, 1.f) : ImVec4(0.10f, 0.16f, 0.21f, 1.f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.16f, 0.52f, 0.56f, 1.f));
    if (ImGui::Button("15S1P LFP (15 kWh)", {sw_w, 24.f}))
        load_demo_15s1p_pack();
    ImGui::PopStyleColor(2);
    ImGui::EndChild();
    ImGui::PopStyleColor();

    // --- Guided 4-Step Live Presentation Storyboard ---
    draw_section_label("LIVE DEMO FLOW (1-CLICK STORY)");
    const float half_btn = (side - 26.f) * 0.5f;
    // Step 1: Fast Immersion Aging (~2-3 s)
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.12f, 0.40f, 0.45f, 1.f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.16f, 0.50f, 0.56f, 1.f));
    if (ImGui::Button("1. Fast Age (Immersed)", {half_btn, 26.f})) {
        restore_clean_lifecycle_session();
        sync_lifecycle_from_enclosure();
        lifecycle_cfg.bms_derating_enabled = true;
        lifecycle_cfg.busbar_fault_enabled = false;
        lifecycle_cfg.initial_aging_pct = 0.f;
        lifecycle_cfg.dcir_spread_pct = 8.f;
        lifecycle_cfg.capacity_spread_pct = 2.f;
        lifecycle_cfg.cooling_spread_pct = 12.f;
        lifecycle_cfg.max_cycles = is_4x4_pack ? 1200 : 2500;
        lifecycle_speed_cps = 450.f;
        reset_lifecycle_view(/*randomize_seed=*/true);
        lifecycle_running = true;
        lifecycle_active_preset = 0;
        lifecycle_status_msg = "Fast aging with realistic cell tolerances & immersion cooling...";
    }
    ImGui::PopStyleColor(2);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Ages the pack in ~2-3 seconds with dielectric immersion cooling and cell tolerances.");
    ImGui::SameLine();

    // Step 2: Instant 50-Pack Spread (~0.3 s)
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.22f, 0.20f, 0.44f, 1.f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.30f, 0.27f, 0.56f, 1.f));
    if (ImGui::Button("2. 50-Pack Spread", {half_btn, 26.f})) {
        restore_clean_lifecycle_session();
        LifecycleSolver batch_solver;
        LifecycleSolverConfig bcfg = lifecycle_cfg;
        bcfg.dcir_spread_pct = std::max(8.f, bcfg.dcir_spread_pct);
        bcfg.capacity_spread_pct = std::max(2.f, bcfg.capacity_spread_pct);
        bcfg.cooling_spread_pct = std::max(12.f, bcfg.cooling_spread_pct);
        bcfg.busbar_fault_prob = std::max(0.10f, bcfg.busbar_fault_prob);
        lifecycle_cfg.dcir_spread_pct = bcfg.dcir_spread_pct;
        lifecycle_cfg.capacity_spread_pct = bcfg.capacity_spread_pct;
        lifecycle_cfg.cooling_spread_pct = bcfg.cooling_spread_pct;
        lifecycle_cfg.busbar_fault_prob = bcfg.busbar_fault_prob;
        const int n_runs = 50;
        int safe_n = 0, isc_n = 0, run_n = 0;
        std::vector<double> final_sohs, eol80s;
        std::uint64_t worst_seed = 42ULL;
        double worst_soh = 1e9;
        int earliest_run = 1000000000;
        std::string culprit_id;
        for (int r = 0; r < n_runs; ++r) {
            const std::uint64_t seed = 42ULL + static_cast<std::uint64_t>(r) * 0x9E3779B97F4A7C15ULL;
            batch_solver.set_seed_nonce(seed);
            batch_solver.reset(session.scenario(), bcfg);
            int eol = -1, isc = -1, tr_c = -1;
            double f_soh = 100.0;
            while (batch_solver.step_cycle(bcfg)) {
                const auto& rec = batch_solver.history().back();
                f_soh = double(rec.min_soh_pct);
                if (eol < 0 && rec.min_soh_pct <= 80.f) eol = rec.cycle;
                if (isc < 0 && rec.max_short_hazard_ratio >= 1.f) isc = rec.cycle;
                if (rec.runaway_triggered) { tr_c = rec.cycle; break; }
            }
            final_sohs.push_back(f_soh);
            if (eol > 0) eol80s.push_back(double(eol));
            if (tr_c > 0) {
                run_n++;
                if (tr_c < earliest_run) { earliest_run = tr_c; worst_seed = seed; culprit_id = batch_solver.trigger_cell_id(); }
            } else if (isc > 0) { isc_n++; } else { safe_n++; }
            if (run_n == 0 && f_soh < worst_soh) { worst_soh = f_soh; worst_seed = seed; }
        }
        std::sort(final_sohs.begin(), final_sohs.end());
        std::sort(eol80s.begin(), eol80s.end());
        const auto pct = [](const std::vector<double>& v, double p) {
            return v.empty() ? 0.0 : v[std::min(v.size() - 1, std::size_t(std::round(p * double(v.size() - 1))))];
        };
        char buf[384];
        std::snprintf(buf, sizeof(buf),
                      "50-Pack Spread: Safe %d%% | ISC %d%% | Runaway %d%% | SOH P5/P50/P95: %.1f/%.1f/%.1f%%",
                      (100 * safe_n) / n_runs, (100 * isc_n) / n_runs, (100 * run_n) / n_runs,
                      pct(final_sohs, 0.05), pct(final_sohs, 0.50), pct(final_sohs, 0.95));
        lifecycle_batch_summary = buf;
        lifecycle_batch_worst_seed = worst_seed;
        // Immediately display the worst pack in 3D!
        lifecycle_running = false;
        lifecycle.set_seed_nonce(worst_seed);
        lifecycle.reset(session.scenario(), session.mesh(), lifecycle_cfg);
        while (lifecycle.step_cycle(lifecycle_cfg)) {}
        if (!lifecycle.history().empty())
            apply_lifecycle_frame(int(lifecycle.history().size()) - 1);
        lifecycle_status_msg = buf;
    }
    ImGui::PopStyleColor(2);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Runs 50 packs with OEM cell tolerances in <0.5 s and loads the worst-case aged pack into 3D.");

    // Step 3: 3D CUDA Immersed (Contained / No Cascade)
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.10f, 0.36f, 0.28f, 1.f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.14f, 0.48f, 0.36f, 1.f));
    if (ImGui::Button("3. 3D: Immersed (Safe)", {half_btn, 26.f})) {
        restore_clean_lifecycle_session();
        sync_lifecycle_from_enclosure();
        if (lifecycle.history().empty()) {
            reset_lifecycle_view(/*randomize_seed=*/false);
            const int target = std::min(lifecycle_cfg.max_cycles, 800);
            for (int k = 0; k < target && lifecycle.step_cycle(lifecycle_cfg); ++k) {}
        }
        const int idx = std::max(0, int(lifecycle.history().size()) - 1);
        escalate_lifecycle_to_3d(idx);
    }
    ImGui::PopStyleColor(2);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Launches live 3D CUDA thermal runaway WITH dielectric immersion fluid (quenched, zero flames, no cascade).");
    ImGui::SameLine();

    // Step 4: 3D CUDA Drained Air (Full Fire & Thermal Cascade!)
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.62f, 0.16f, 0.14f, 1.f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.76f, 0.21f, 0.18f, 1.f));
    if (ImGui::Button("4. 3D: Air (CASCADE!)", {half_btn, 26.f})) {
        restore_clean_lifecycle_session();
        sync_lifecycle_from_enclosure();
        lifecycle_cfg.use_custom_medium = false;
        lifecycle_cfg.fluid = FluidPreset::AirOnly;
        lifecycle_cfg.flow_rate_l_min = 0.0f;
        lifecycle_cfg.bms_derating_enabled = false;
        if (lifecycle.history().empty()) {
            reset_lifecycle_view(/*randomize_seed=*/false);
            const int target = std::min(lifecycle_cfg.max_cycles, 400);
            for (int k = 0; k < target && lifecycle.step_cycle(lifecycle_cfg); ++k) {}
        }
        const int idx = std::max(0, int(lifecycle.history().size()) - 1);
        escalate_lifecycle_to_3d(idx);
    }
    ImGui::PopStyleColor(2);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Drains dielectric fluid to Air (23% O2) and launches live 3D CUDA -> full flames, venting & cell-to-cell cascade!");

    // --- Extra Quick Fault Presets ---
    draw_section_label("WHAT-IF FAULT SCENARIOS");
    auto preset_btn = [&](int id, const char* label, const char* tip, auto apply_fn, bool is_danger = false) {
        const bool active = (lifecycle_active_preset == id);
        const ImVec4 bg = active ? (is_danger ? ImVec4(0.58f, 0.18f, 0.16f, 1.f) : ImVec4(0.12f, 0.42f, 0.46f, 1.f))
                                 : (is_danger ? ImVec4(0.24f, 0.12f, 0.13f, 1.f) : ImVec4(0.10f, 0.16f, 0.21f, 1.f));
        const ImVec4 hov = active ? (is_danger ? ImVec4(0.68f, 0.22f, 0.19f, 1.f) : ImVec4(0.16f, 0.50f, 0.54f, 1.f))
                                  : (is_danger ? ImVec4(0.38f, 0.16f, 0.16f, 1.f) : ImVec4(0.13f, 0.29f, 0.36f, 1.f));
        ImGui::PushStyleColor(ImGuiCol_Button, bg);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, hov);
        if (is_danger && !active) ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.67f, 0.30f, 1.f));
        if (ImGui::Button(label, {(side - 26.f) * 0.5f, 26.f})) {
            restore_clean_lifecycle_session();
            lifecycle.randomize_seed();
            apply_fn();
            lifecycle_active_preset = id;
            reset_lifecycle_view(/*randomize_seed=*/false);
            lifecycle_running = true;
            lifecycle_status_msg.clear();
        }
        if (is_danger && !active) ImGui::PopStyleColor();
        ImGui::PopStyleColor(2);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", tip);
    };

    preset_btn(
        0, "Nominal (Safe)",
        "BharatDC001 200 A (10 kW), Synthetic PAO 12 L/min, Inlet 28 C, BMS ON.\nPack stays < 35 C across 1500 cycles.",
        [&]() {
            sync_lifecycle_from_enclosure();
            lifecycle_cfg.bms_derating_enabled = true;
            lifecycle_cfg.sensor_mode = BmsSensorMode::Hotspot;
            lifecycle_cfg.derating_curve = default_derating_curve();
            lifecycle_cfg.busbar_fault_enabled = false;
            lifecycle_cfg.initial_aging_pct = 0.f;
        });
    ImGui::SameLine();
    preset_btn(
        1, "Hot Summer 48C",
        "Extreme Indian summer (Inlet 44 C, Ambient 48 C).\nCustom BMS smoothly derates current from 200 A to keep pack safe.",
        [&]() {
            sync_lifecycle_from_enclosure();
            lifecycle_cfg.flow_rate_l_min = std::max(10.f, lifecycle_cfg.flow_rate_l_min * 0.85f);
            lifecycle_cfg.inlet_temp_c = 44.f;
            lifecycle_cfg.ambient_temp_c = 48.f;
            lifecycle_cfg.radiator_g_w_k = 140.f;
            lifecycle_cfg.bms_derating_enabled = true;
            lifecycle_cfg.sensor_mode = BmsSensorMode::Hotspot;
            lifecycle_cfg.derating_curve = default_derating_curve();
            lifecycle_cfg.busbar_fault_enabled = false;
            lifecycle_cfg.initial_aging_pct = 0.f;
        });

    preset_btn(
        2, "Pump Fault 10%",
        "Immersion pump degrades to 1.0 L/min.\nFluid warms up along pack; BMS clamps charge current to prevent runaway.",
        [&]() {
            sync_lifecycle_from_enclosure();
            lifecycle_cfg.flow_rate_l_min = 1.0f;
            lifecycle_cfg.inlet_temp_c = 34.f;
            lifecycle_cfg.ambient_temp_c = 40.f;
            lifecycle_cfg.radiator_g_w_k = 120.f;
            lifecycle_cfg.bms_derating_enabled = true;
            lifecycle_cfg.sensor_mode = BmsSensorMode::Hotspot;
            lifecycle_cfg.derating_curve = default_derating_curve();
            lifecycle_cfg.busbar_fault_enabled = false;
            lifecycle_cfg.initial_aging_pct = 0.f;
        });
    ImGui::SameLine();
    preset_btn(
        3, "Pump+BMS Fault!",
        "Fluid drained / pump stalls (0.1 L/min) + BMS OFF + 2.8 mOhm fault.\nTriggers RUNAWAY in a few cycles -> click ESCALATE TO 3D CUDA!",
        [&]() {
            sync_lifecycle_from_enclosure();
            lifecycle_cfg.use_custom_medium = false;
            lifecycle_cfg.fluid = FluidPreset::AirOnly;
            lifecycle_cfg.flow_rate_l_min = 0.1f;
            lifecycle_cfg.inlet_temp_c = 42.f;
            lifecycle_cfg.ambient_temp_c = 48.f;
            lifecycle_cfg.radiator_g_w_k = 20.f;
            lifecycle_cfg.bms_derating_enabled = false;
            lifecycle_cfg.busbar_fault_enabled = true;
            const int n_cells = std::max(1, int(lifecycle.cell_ids().size()));
            lifecycle_cfg.busbar_fault_cell = int(lifecycle.active_seed() % std::uint64_t(n_cells));
            lifecycle_cfg.busbar_fault_mohm = 2.8f;
            lifecycle_cfg.initial_aging_pct = 20.f;
        },
        /*is_danger=*/true);

    preset_btn(
        4, "Busbar Fault 2mO",
        "2.0 mOhm loose busbar on center cell.\nCompare Sensor=Outlet vs Hotspot to test BMS visibility of local faults!",
        [&]() {
            sync_lifecycle_from_enclosure();
            lifecycle_cfg.flow_rate_l_min = std::max(10.f, lifecycle_cfg.flow_rate_l_min * 0.85f);
            lifecycle_cfg.inlet_temp_c = 32.f;
            lifecycle_cfg.ambient_temp_c = 36.f;
            lifecycle_cfg.radiator_g_w_k = 160.f;
            lifecycle_cfg.bms_derating_enabled = true;
            lifecycle_cfg.sensor_mode = BmsSensorMode::Hotspot;
            lifecycle_cfg.derating_curve = default_derating_curve();
            lifecycle_cfg.busbar_fault_enabled = true;
            lifecycle_cfg.busbar_fault_mohm = 2.0f;
            lifecycle_cfg.initial_aging_pct = 0.f;
        });
    ImGui::SameLine();
    preset_btn(
        5, "Cold Charge 2C",
        "Winter fast charging at 2 C.\nBMS cold-derating ramp limits current to prevent lithium plating.",
        [&]() {
            sync_lifecycle_from_enclosure();
            lifecycle_cfg.flow_rate_l_min = std::max(8.f, lifecycle_cfg.flow_rate_l_min * 0.65f);
            lifecycle_cfg.inlet_temp_c = 2.f;
            lifecycle_cfg.ambient_temp_c = 2.f;
            lifecycle_cfg.radiator_g_w_k = 120.f;
            lifecycle_cfg.bms_derating_enabled = true;
            lifecycle_cfg.sensor_mode = BmsSensorMode::Hotspot;
            lifecycle_cfg.derating_curve = default_derating_curve();
            lifecycle_cfg.busbar_fault_enabled = false;
            lifecycle_cfg.initial_aging_pct = 0.f;
        });

    // --- Section 1: Enclosure Cooling (read from Pack Contract) + Fault Overrides ---
    if (ImGui::CollapsingHeader("1. Enclosure Cooling & Fault Overrides", ImGuiTreeNodeFlags_DefaultOpen)) {
        const std::string cid = primary_enclosure_id(session.document());
        const auto enc_flow = cid.empty() ? EnclosureFlowAnalysis{} : analyze_enclosure_flow(session.document(), cid);
        ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.07f, 0.11f, 0.16f, 0.95f));
        ImGui::BeginChild("enc_cooling_card", {0, 114.f}, true, ImGuiWindowFlags_NoScrollbar);
        ImGui::TextColored({0.46f, 0.88f, 0.82f, 1.f}, "%s  (%s)", enc_flow.medium.name.c_str(),
                           enc_flow.forced_active ? enc_flow.flow_axis_label.c_str() : "Passive");
        ImGui::TextDisabled("Ports: %d IN | %d OUT | %d PRV | %d VENT", enc_flow.inlet_count,
                            enc_flow.outlet_count, enc_flow.relief_count, enc_flow.passive_vent_count);
        ImGui::TextDisabled("Contract: %.1f L/min | dP %.0f Pa | %.2f W", enc_flow.effective_flow_l_min,
                            enc_flow.effective_delta_p_pa, enc_flow.effective_pump_power_w);
        ImGui::Spacing();
        if (ImGui::SmallButton("Edit in Enclosure")) {
            editor.show();
        }
        ImGui::SameLine();
        if (ImGui::SmallButton("Sync")) {
            sync_lifecycle_from_enclosure();
            reset_lifecycle_view(/*randomize_seed=*/false);
        }
        ImGui::EndChild();
        ImGui::PopStyleColor();

        ImGui::TextDisabled("What-If / Fault Overrides (temporary, non-destructive):");
        ImGui::PushItemWidth(-120.f);
        bool drained = (lifecycle_cfg.fluid == FluidPreset::AirOnly && !lifecycle_cfg.use_custom_medium);
        if (ImGui::Checkbox("Drain Fluid / Air Only (Fault)", &drained)) {
            if (drained) {
                lifecycle_cfg.use_custom_medium = false;
                lifecycle_cfg.fluid = FluidPreset::AirOnly;
            } else {
                sync_lifecycle_from_enclosure();
            }
        }
        ImGui::SliderFloat("Flow Override (L/min)", &lifecycle_cfg.flow_rate_l_min, 0.0f, 30.0f, "%.1f");
        ImGui::SliderFloat("Inlet T (C)", &lifecycle_cfg.inlet_temp_c, -10.f, 55.f, "%.1f");
        ImGui::SliderFloat("Ambient (C)", &lifecycle_cfg.ambient_temp_c, -10.f, 60.f, "%.1f");
        ImGui::SliderFloat("Radiator (W/K)", &lifecycle_cfg.radiator_g_w_k, 15.f, 400.f, "%.0f");
        ImGui::PopItemWidth();
    }

    // --- Section 2: Custom BMS Thermal Derating Law I(T) ---
    if (ImGui::CollapsingHeader("2. Custom BMS Law I(T)", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("Enable BMS Derating", &lifecycle_cfg.bms_derating_enabled);
        ImGui::PushItemWidth(-120.f);
        int sensor_idx = int(lifecycle_cfg.sensor_mode);
        if (ImGui::Combo("BMS Sensor", &sensor_idx, "Hotspot (Max)\0Pack Mean\0Inlet Cell\0Outlet Cell\0"))
            lifecycle_cfg.sensor_mode = BmsSensorMode(sensor_idx);
        ImGui::PopItemWidth();
        const float half_w = (side - 38.f) * 0.5f;
        ImGui::SetNextItemWidth(half_w);
        ImGui::DragFloat("##cutoff", &lifecycle_cfg.bms_cutoff_c, 0.5f, 35.f, 95.f, "Cut %.0f C");
        ImGui::SameLine();
        ImGui::SetNextItemWidth(half_w);
        ImGui::DragFloat("##resume", &lifecycle_cfg.bms_resume_c, 0.5f, 25.f, lifecycle_cfg.bms_cutoff_c - 1.f,
                         "Res %.0f C");

        // Live I(T) Derating Curve Mini-Plot
        if (ImPlot::BeginPlot("##bms_curve", {-1.f, 118.f}, ImPlotFlags_NoLegend | ImPlotFlags_NoMenus)) {
            ImPlot::SetupAxes("T_sensor (C)", "I (%)", ImPlotAxisFlags_None, ImPlotAxisFlags_None);
            ImPlot::SetupAxisLimits(ImAxis_X1, -5.0, 75.0, ImPlotCond_Always);
            ImPlot::SetupAxisLimits(ImAxis_Y1, -5.0, 112.0, ImPlotCond_Always);
            std::vector<float> xs, ys;
            xs.reserve(81);
            ys.reserve(81);
            for (int t = -5; t <= 75; ++t) {
                xs.push_back(float(t));
                const float pct = lifecycle_cfg.bms_derating_enabled
                                      ? (t >= lifecycle_cfg.bms_cutoff_c
                                             ? 0.f
                                             : 100.f * LifecycleEngine::evaluate_derating(lifecycle_cfg.derating_curve, float(t)))
                                      : 100.f;
                ys.push_back(pct);
            }
            ImPlot::PushStyleColor(ImPlotCol_Line, lifecycle_cfg.bms_derating_enabled ? ImVec4(0.25f, 0.88f, 0.82f, 1.f)
                                                                                       : ImVec4(0.85f, 0.35f, 0.35f, 0.8f));
            ImPlot::PlotLine("I(T)", xs.data(), ys.data(), int(xs.size()));
            ImPlot::PopStyleColor();

            // Cutoff vertical marker
            const float cx[2] = {lifecycle_cfg.bms_cutoff_c, lifecycle_cfg.bms_cutoff_c};
            const float cy[2] = {0.f, 110.f};
            ImPlot::PushStyleColor(ImPlotCol_Line, ImVec4(0.95f, 0.30f, 0.25f, 0.7f));
            ImPlot::PlotLine("Cutoff", cx, cy, 2);
            ImPlot::PopStyleColor();

            // Live operating point marker
            if (!lifecycle.history().empty() && lifecycle_view_index >= 0) {
                const int idx = std::clamp(lifecycle_view_index, 0, int(lifecycle.history().size()) - 1);
                const auto& rec = lifecycle.history()[idx];
                const float px = rec.t_sensor_c;
                const float py = rec.derating_pct;
                ImPlot::SetNextMarkerStyle(ImPlotMarker_Circle, 6.f, ImVec4(1.0f, 0.55f, 0.15f, 1.f), 1.5f,
                                           ImVec4(1.0f, 0.92f, 0.70f, 1.f));
                ImPlot::PlotScatter("Now", &px, &py, 1);
            }
            ImPlot::EndPlot();
        }

        // Editable custom piecewise-linear table + CSV import/export
        if (ImGui::TreeNode("Edit Custom I(T) Table / CSV")) {
            bool modified = false;
            if (ImGui::BeginTable("derating_tbl", 3, ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
                ImGui::TableSetupColumn("T (C)", ImGuiTableColumnFlags_WidthStretch, 1.0f);
                ImGui::TableSetupColumn("I (%)", ImGuiTableColumnFlags_WidthStretch, 1.0f);
                ImGui::TableSetupColumn("", ImGuiTableColumnFlags_WidthFixed, 24.f);
                ImGui::TableHeadersRow();
                int remove_idx = -1;
                for (int i = 0; i < int(lifecycle_cfg.derating_curve.size()); ++i) {
                    auto& pt = lifecycle_cfg.derating_curve[i];
                    ImGui::TableNextRow();
                    ImGui::PushID(i);
                    ImGui::TableSetColumnIndex(0);
                    ImGui::SetNextItemWidth(-1.f);
                    if (ImGui::DragFloat("##t", &pt.temp_c, 0.5f, -30.f, 120.f, "%.1f")) modified = true;
                    ImGui::TableSetColumnIndex(1);
                    ImGui::SetNextItemWidth(-1.f);
                    float pct = pt.current_fraction * 100.f;
                    if (ImGui::DragFloat("##i", &pct, 1.f, 0.f, 100.f, "%.0f%%")) {
                        pt.current_fraction = std::clamp(pct * 0.01f, 0.f, 1.f);
                        modified = true;
                    }
                    ImGui::TableSetColumnIndex(2);
                    if (lifecycle_cfg.derating_curve.size() > 2 && ImGui::SmallButton("x"))
                        remove_idx = i;
                    ImGui::PopID();
                }
                ImGui::EndTable();
                if (remove_idx >= 0) {
                    lifecycle_cfg.derating_curve.erase(lifecycle_cfg.derating_curve.begin() + remove_idx);
                    modified = true;
                }
            }
            if (modified) {
                std::sort(lifecycle_cfg.derating_curve.begin(), lifecycle_cfg.derating_curve.end(),
                          [](const auto& a, const auto& b) { return a.temp_c < b.temp_c; });
            }
            if (ImGui::SmallButton("+ Add Point")) {
                const float last_t = lifecycle_cfg.derating_curve.empty() ? 45.f : lifecycle_cfg.derating_curve.back().temp_c + 4.f;
                lifecycle_cfg.derating_curve.push_back({std::min(110.f, last_t), 0.f});
            }
            ImGui::SameLine();
            if (ImGui::SmallButton("Reset Default"))
                lifecycle_cfg.derating_curve = default_derating_curve();

            char path_buf[256]{};
            std::snprintf(path_buf, sizeof(path_buf), "%s", lifecycle_csv_path.c_str());
            ImGui::SetNextItemWidth(-1.f);
            if (ImGui::InputText("##csv_path", path_buf, sizeof(path_buf)))
                lifecycle_csv_path = path_buf;
            if (ImGui::SmallButton("Load CSV")) {
                std::string err;
                if (LifecycleEngine::load_derating_csv(lifecycle_csv_path, lifecycle_cfg.derating_curve, err))
                    lifecycle_status_msg = "Loaded BMS curve from " + lifecycle_csv_path;
                else
                    lifecycle_status_msg = err;
            }
            ImGui::SameLine();
            if (ImGui::SmallButton("Save CSV")) {
                std::string err;
                if (LifecycleEngine::save_derating_csv(lifecycle_csv_path, lifecycle_cfg.derating_curve, err))
                    lifecycle_status_msg = "Saved BMS curve to " + lifecycle_csv_path;
                else
                    lifecycle_status_msg = err;
            }
            ImGui::TreePop();
        }
    }

    // --- Section 3: Charge Profile & Fault Injection (Aging kinetics are owned by cell material model) ---
    if (ImGui::CollapsingHeader("3. Charge Profile & Faults")) {
        ImGui::PushItemWidth(-130.f);
        ImGui::SliderInt("Max Cycles", &lifecycle_cfg.max_cycles, 100, 6000);
        ImGui::SliderFloat("Charge I (A)", &lifecycle_cfg.charge_current_a, 10.f, 400.f, "%.0f A");
        ImGui::SliderFloat("Station Cap (kW)", &lifecycle_cfg.station_power_kw, 0.f, 50.f, "%.1f kW");
        ImGui::SliderFloat("Charge Win (min)", &lifecycle_cfg.charge_window_min, 10.f, 90.f, "%.0f min");
        ImGui::SliderFloat("Discharge I (A)", &lifecycle_cfg.discharge_current_a, 10.f, 350.f, "%.0f A");
        ImGui::Separator();
        ImGui::TextDisabled("Aging law (%s):", lifecycle.material_aging_label().c_str());
        ImGui::TextDisabled("  eps_chg=%.2e /Qnom  |  sigma_deg=%.2f",
                            lifecycle.material_eps_chg(), lifecycle.material_prod_cond_ratio());
        ImGui::SliderFloat("Initial Aging (%)", &lifecycle_cfg.initial_aging_pct, 0.f, 35.f, "%.0f%%");
        ImGui::Separator();
        ImGui::Checkbox("Busbar Contact Fault", &lifecycle_cfg.busbar_fault_enabled);
        if (lifecycle_cfg.busbar_fault_enabled) {
            const int n_cells = std::max(1, int(lifecycle.cell_ids().size()));
            ImGui::SliderInt("Fault Cell #", &lifecycle_cfg.busbar_fault_cell, 0, n_cells - 1);
            ImGui::SliderFloat("Fault R (mOhm)", &lifecycle_cfg.busbar_fault_mohm, 0.2f, 5.0f, "%.2f mO");
        }
        ImGui::PopItemWidth();
    }

    // --- Section 4: Batch Manufacturing Spread (Cell Tolerances, parity with Cloud) ---
    if (ImGui::CollapsingHeader("4. Batch Spread (Cell Tolerances)")) {
        ImGui::PushItemWidth(-130.f);
        ImGui::SliderInt("Packs (N)", &lifecycle_batch_runs, 10, 100);
        ImGui::SliderFloat("DCIR Spread (%)", &lifecycle_cfg.dcir_spread_pct, 0.f, 25.f, "+/- %.1f%%");
        ImGui::SliderFloat("Cap Spread (%)", &lifecycle_cfg.capacity_spread_pct, 0.f, 10.f, "+/- %.1f%%");
        ImGui::SliderFloat("Cool Spread (%)", &lifecycle_cfg.cooling_spread_pct, 0.f, 30.f, "+/- %.1f%%");
        ImGui::SliderFloat("Tab Defect (%)", &lifecycle_cfg.busbar_fault_prob, 0.f, 0.25f, "%.2f");
        ImGui::PopItemWidth();

        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.12f, 0.42f, 0.46f, 1.f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.16f, 0.52f, 0.56f, 1.f));
        if (ImGui::Button("Run Batch Spread", {-1.f, 26.f})) {
            LifecycleSolver batch_solver;
            LifecycleSolverConfig bcfg = lifecycle_cfg;
            if (bcfg.dcir_spread_pct <= 0.f && bcfg.capacity_spread_pct <= 0.f && bcfg.cooling_spread_pct <= 0.f) {
                bcfg.dcir_spread_pct = 8.f;
                bcfg.capacity_spread_pct = 2.f;
                lifecycle_cfg.dcir_spread_pct = 8.f;
                lifecycle_cfg.capacity_spread_pct = 2.f;
            }
            const int n_runs = std::clamp(lifecycle_batch_runs, 10, 100);
            int safe_n = 0, isc_n = 0, run_n = 0;
            std::vector<double> final_sohs, eol80s;
            std::uint64_t worst_seed = 42ULL;
            double worst_soh = 1e9;
            int earliest_run = 1000000000;
            std::string culprit_id;
            for (int r = 0; r < n_runs; ++r) {
                const std::uint64_t seed = 42ULL + static_cast<std::uint64_t>(r) * 0x9E3779B97F4A7C15ULL;
                batch_solver.set_seed_nonce(seed);
                batch_solver.reset(session.scenario(), bcfg);
                int eol = -1, isc = -1, tr_c = -1;
                double f_soh = 100.0;
                while (batch_solver.step_cycle(bcfg)) {
                    const auto& rec = batch_solver.history().back();
                    f_soh = double(rec.min_soh_pct);
                    if (eol < 0 && rec.min_soh_pct <= 80.f) eol = rec.cycle;
                    if (isc < 0 && rec.max_short_hazard_ratio >= 1.f) isc = rec.cycle;
                    if (rec.runaway_triggered) {
                        tr_c = rec.cycle;
                        break;
                    }
                }
                final_sohs.push_back(f_soh);
                if (eol > 0) eol80s.push_back(double(eol));
                if (tr_c > 0) {
                    run_n++;
                    if (tr_c < earliest_run) {
                        earliest_run = tr_c;
                        worst_seed = seed;
                        culprit_id = batch_solver.trigger_cell_id();
                    }
                } else if (isc > 0) {
                    isc_n++;
                } else {
                    safe_n++;
                }
                if (run_n == 0 && f_soh < worst_soh) {
                    worst_soh = f_soh;
                    worst_seed = seed;
                }
            }
            std::sort(final_sohs.begin(), final_sohs.end());
            std::sort(eol80s.begin(), eol80s.end());
            const auto pct = [](const std::vector<double>& v, double p) {
                if (v.empty()) return 0.0;
                return v[std::min(v.size() - 1, std::size_t(std::round(p * double(v.size() - 1))))];
            };
            char buf[384];
            if (!eol80s.empty()) {
                std::snprintf(buf, sizeof(buf),
                              "N=%d packs | Safe %d%% | ISC %d%% | Runaway %d%%\n"
                              "SOH P5/P50/P95: %.1f%% / %.1f%% / %.1f%%\n"
                              "EOL80 P5/P50/P95: %.0f / %.0f / %.0f cyc%s%s",
                              n_runs, (100 * safe_n) / n_runs, (100 * isc_n) / n_runs, (100 * run_n) / n_runs,
                              pct(final_sohs, 0.05), pct(final_sohs, 0.50), pct(final_sohs, 0.95),
                              pct(eol80s, 0.05), pct(eol80s, 0.50), pct(eol80s, 0.95),
                              culprit_id.empty() ? "" : "\nEarliest trigger: ", culprit_id.c_str());
            } else {
                std::snprintf(buf, sizeof(buf),
                              "N=%d packs | Safe %d%% | ISC %d%% | Runaway %d%%\n"
                              "SOH P5/P50/P95: %.1f%% / %.1f%% / %.1f%%\n"
                              "EOL80: >%d cyc%s%s",
                              n_runs, (100 * safe_n) / n_runs, (100 * isc_n) / n_runs, (100 * run_n) / n_runs,
                              pct(final_sohs, 0.05), pct(final_sohs, 0.50), pct(final_sohs, 0.95),
                              bcfg.max_cycles,
                              culprit_id.empty() ? "" : "\nEarliest trigger: ", culprit_id.c_str());
            }
            lifecycle_batch_summary = buf;
            lifecycle_batch_worst_seed = worst_seed;
        }
        ImGui::PopStyleColor(2);

        if (!lifecycle_batch_summary.empty()) {
            ImGui::Spacing();
            ImGui::TextWrapped("%s", lifecycle_batch_summary.c_str());
            if (lifecycle_batch_worst_seed != 0 && ImGui::SmallButton("Inspect Worst / Triggered Pack in 3D")) {
                restore_clean_lifecycle_session();
                lifecycle_running = false;
                lifecycle.set_seed_nonce(lifecycle_batch_worst_seed);
                lifecycle.reset(session.scenario(), session.mesh(), lifecycle_cfg);
                while (lifecycle.step_cycle(lifecycle_cfg)) {}
                if (!lifecycle.history().empty())
                    apply_lifecycle_frame(int(lifecycle.history().size()) - 1);
            }
        }
    }

    if (!lifecycle_status_msg.empty()) {
        ImGui::Spacing();
        ImGui::TextWrapped("%s", lifecycle_status_msg.c_str());
    }
    ImGui::End();
}

void ViewerWindow::draw_lifecycle_hud(ImVec2 origin, ImVec2 size) {
    ensure_lifecycle_bound();
    auto* dl = ImGui::GetWindowDrawList();
    const bool has_rec = !lifecycle.history().empty() && lifecycle_view_index >= 0;
    const int idx = has_rec ? std::clamp(lifecycle_view_index, 0, int(lifecycle.history().size()) - 1) : -1;
    const LifecycleCycleRecord empty_rec{};
    const auto& rec = has_rec ? lifecycle.history()[idx] : empty_rec;

    // Top translucent KPI banner
    const float pad = 12.f;
    const float bar_h = has_rec ? 74.f : 56.f;
    const ImVec2 p0{origin.x + pad, origin.y + pad};
    const ImVec2 p1{origin.x + size.x - pad, origin.y + pad + bar_h};
    dl->AddRectFilled(p0, p1, IM_COL32(14, 20, 28, 215), 6.f);
    dl->AddRect(p0, p1, IM_COL32(62, 118, 130, 140), 6.f, 0, 1.2f);

    char line1[256], line2[256], line3[256];
    line3[0] = '\0';
    if (has_rec) {
        std::snprintf(line1, sizeof(line1),
                      "CYCLE %d / %d    |    SOH %.1f%%    |    R_int %.2fx    |    T_max %.1f C    |    I_BMS %.0f A (%.0f%%)",
                      rec.cycle, lifecycle_cfg.max_cycles, rec.min_soh_pct, rec.max_r_ratio, rec.t_max_c,
                      rec.i_charge_a, rec.derating_pct);
        std::snprintf(line2, sizeof(line2),
                      "Immersion: %s @ %.1f L/min   |   Fluid %.1f -> %.1f C   |   Power %.2f kW   |   Risk %.0f%%",
                      fluid_spec(lifecycle_cfg.fluid).name, lifecycle_cfg.flow_rate_l_min, rec.t_fluid_in_c,
                      rec.t_fluid_out_c, rec.power_kw, rec.max_risk_pct);
        if (rec.fluid_is_liquid) {
            std::snprintf(line3, sizeof(line3),
                          "Loss [cal]: SEI %.2f%% | Plating %.2f%% | Elec %.2f%% | LAM %.2f%%   |   [est*]: Busbar +%.3f mOhm | Fluid %.1f%% (BDV %.1f kV)",
                          rec.loss_sei_pct, rec.loss_plating_pct, rec.loss_electrolyte_pct, rec.loss_lam_pct,
                          rec.max_busbar_ox_mohm, rec.fluid_health_pct, rec.fluid_bdv_kv);
        } else {
            std::snprintf(line3, sizeof(line3),
                          "Loss [cal]: SEI %.2f%% | Plating %.2f%% | Elec %.2f%% | LAM %.2f%%   |   [est*]: Busbar +%.3f mOhm | Air cooled",
                          rec.loss_sei_pct, rec.loss_plating_pct, rec.loss_electrolyte_pct, rec.loss_lam_pct,
                          rec.max_busbar_ox_mohm);
        }
    } else {
        std::snprintf(line1, sizeof(line1),
                      "READY  |  %dS1P  %.1f kWh  %.0f V  |  Press RUN CYCLES or pick a Quick Scenario on the left",
                      lifecycle_cfg.series_count, lifecycle.pack_energy_kwh(), lifecycle.pack_nominal_v());
        std::snprintf(line2, sizeof(line2),
                      "Immersion: %s @ %.1f L/min  (Inlet %.1f C)   |   BharatDC001 %.0f A / %.1f kW   |   BMS %s",
                      fluid_spec(lifecycle_cfg.fluid).name, lifecycle_cfg.flow_rate_l_min, lifecycle_cfg.inlet_temp_c,
                      lifecycle_cfg.charge_current_a, lifecycle_cfg.station_power_kw,
                      lifecycle_cfg.bms_derating_enabled ? "ACTIVE" : "DISABLED");
    }
    dl->AddText({p0.x + 14.f, p0.y + 8.f}, IM_COL32(232, 244, 250, 255), line1);
    dl->AddText({p0.x + 14.f, p0.y + 29.f}, IM_COL32(150, 182, 198, 255), line2);
    if (line3[0] != '\0')
        dl->AddText({p0.x + 14.f, p0.y + 50.f}, IM_COL32(142, 212, 194, 240), line3);

    // Status pill on right side of banner (unified teal / amber / danger red palette)
    const char* badge_text = "STANDBY";
    ImU32 badge_bg = IM_COL32(26, 41, 54, 235);
    ImU32 badge_fg = IM_COL32(180, 200, 214, 255);
    if (has_rec) {
        if (rec.runaway_triggered) {
            const float pulse = 0.78f + 0.22f * std::sin(float(ImGui::GetTime() * 8.0));
            badge_text = "RUNAWAY -> 3D CUDA";
            badge_bg = IM_COL32(int(196 * pulse), 44, 38, 245);
            badge_fg = IM_COL32(255, 246, 240, 255);
        } else if (rec.cutoff_active) {
            badge_text = "BMS CUTOFF (0 A)";
            badge_bg = IM_COL32(158, 76, 24, 240);
            badge_fg = IM_COL32(255, 240, 220, 255);
        } else if (rec.derating_active) {
            badge_text = "BMS DERATING";
            badge_bg = IM_COL32(132, 88, 26, 235);
            badge_fg = IM_COL32(255, 224, 168, 255);
        } else {
            badge_text = "SAFE / NOMINAL";
            badge_bg = IM_COL32(26, 86, 92, 235);
            badge_fg = IM_COL32(108, 234, 214, 255);
        }
    }
    const ImVec2 tsz = ImGui::CalcTextSize(badge_text);
    const ImVec2 b0{p1.x - tsz.x - 30.f, p0.y + 13.f};
    const ImVec2 b1{p1.x - 10.f, p0.y + 43.f};
    dl->AddRectFilled(b0, b1, badge_bg, 5.f);
    dl->AddText({b0.x + 10.f, b0.y + (30.f - tsz.y) * 0.5f}, badge_fg, badge_text);

    // Bottom-left compact animated cooling-loop schematic + adaptive color-bar legend
    const float leg_w = 190.f;
    const ImVec2 l0{origin.x + 16.f, origin.y + size.y - 44.f};
    const bool has_liquid = (lifecycle_cfg.fluid != FluidPreset::AirOnly);
    const float flow_val = has_liquid ? lifecycle_cfg.flow_rate_l_min : 0.f;
    const float t_in_disp = has_rec ? rec.t_fluid_in_c : lifecycle_cfg.inlet_temp_c;
    const float t_out_disp = has_rec ? rec.t_fluid_out_c : (lifecycle_cfg.inlet_temp_c + 2.5f);
    dl->AddRectFilled({l0.x - 8.f, l0.y - 54.f}, {l0.x + leg_w + 225.f, l0.y + 28.f}, IM_COL32(10, 15, 22, 210), 6.f);
    dl->AddRect({l0.x - 8.f, l0.y - 54.f}, {l0.x + leg_w + 225.f, l0.y + 28.f}, IM_COL32(36, 62, 78, 160), 6.f);

    // Schematic animated flow loop: IN -> • • • -> [PACK] -> • • • -> OUT | PUMP
    const float sy = l0.y - 36.f;
    char in_lbl[32], out_lbl[48];
    std::snprintf(in_lbl, sizeof(in_lbl), "IN %.1f C", t_in_disp);
    if (!has_liquid)
        std::snprintf(out_lbl, sizeof(out_lbl), "NO FLUID (AIR)");
    else if (flow_val < 0.2f)
        std::snprintf(out_lbl, sizeof(out_lbl), "OUT %.1f C | STALLED", t_out_disp);
    else
        std::snprintf(out_lbl, sizeof(out_lbl), "OUT %.1f C | %.1f L/min", t_out_disp, flow_val);

    dl->AddText({l0.x, sy - 7.f}, has_liquid ? IM_COL32(76, 224, 204, 255) : IM_COL32(242, 84, 68, 255), in_lbl);
    const float pipe1_x0 = l0.x + 68.f, pipe1_x1 = l0.x + 122.f;
    const float pack_x0 = l0.x + 126.f, pack_x1 = l0.x + 180.f;
    const float pipe2_x0 = l0.x + 184.f, pipe2_x1 = l0.x + 238.f;
    const ImU32 pipe_col = has_liquid ? IM_COL32(42, 92, 112, 220) : IM_COL32(110, 48, 48, 200);
    dl->AddLine({pipe1_x0, sy}, {pipe1_x1, sy}, pipe_col, 2.5f);
    dl->AddLine({pipe2_x0, sy}, {pipe2_x1, sy}, pipe_col, 2.5f);
    dl->AddRectFilled({pack_x0, sy - 9.f}, {pack_x1, sy + 9.f}, IM_COL32(18, 34, 46, 240), 3.f);
    dl->AddRect({pack_x0, sy - 9.f}, {pack_x1, sy + 9.f}, IM_COL32(76, 224, 204, 180), 3.f);
    dl->AddText({pack_x0 + 8.f, sy - 7.f}, IM_COL32(228, 237, 245, 255), "PACK");

    if (has_liquid && flow_val > 0.05f) {
        const float rate = 0.25f + 0.09f * std::min(flow_val, 30.f);
        const ImU32 dot_in = IM_COL32(76, 224, 204, 255);
        const ImU32 dot_out = t_out_disp > 48.f ? IM_COL32(255, 130, 64, 255)
                              : t_out_disp > 38.f ? IM_COL32(255, 185, 76, 255)
                                                  : IM_COL32(62, 186, 232, 255);
        for (int k = 0; k < 3; ++k) {
            const float u = std::fmod(float(animation_time) * rate + float(k) / 3.f, 1.f);
            dl->AddCircleFilled({pipe1_x0 + u * (pipe1_x1 - pipe1_x0), sy}, 3.2f, dot_in);
            dl->AddCircleFilled({pipe2_x0 + u * (pipe2_x1 - pipe2_x0), sy}, 3.2f, dot_out);
        }
    }
    const ImU32 out_col = (!has_liquid || flow_val < 0.2f) ? IM_COL32(242, 92, 74, 255)
                          : (t_out_disp > 48.f ? IM_COL32(255, 171, 77, 255) : IM_COL32(150, 212, 232, 255));
    dl->AddText({pipe2_x1 + 8.f, sy - 7.f}, out_col, out_lbl);

    char flow_lbl[80];
    if (flow_val > 0.05f && lifecycle_cfg.has_flow_direction)
        std::snprintf(flow_lbl, sizeof(flow_lbl), "Coolant flow  -->  %s   (Auto thermal scale)",
                      lifecycle_cfg.flow_axis_label.c_str());
    else
        std::snprintf(flow_lbl, sizeof(flow_lbl), "Passive bath (no active flow)   (Auto thermal scale)");
    dl->AddText({l0.x, l0.y - 16.f}, IM_COL32(140, 172, 190, 235), flow_lbl);
    for (int i = 0; i < 64; ++i) {
        const auto rgb = battery::field_rgb(state.visual.field_layer, i / 63.f);
        dl->AddRectFilled({l0.x + leg_w * i / 64.f, l0.y + 4.f},
                          {l0.x + leg_w * (i + 1) / 64.f + 1.f, l0.y + 14.f},
                          ImGui::ColorConvertFloat4ToU32({rgb[0], rgb[1], rgb[2], 1.f}));
    }
    char scale_lbl[64];
    std::snprintf(scale_lbl, sizeof(scale_lbl), "%.0f - %.0f C",
                  state.visual.temperature_min_k - 273.15f, state.visual.temperature_max_k - 273.15f);
    dl->AddText({l0.x + leg_w + 10.f, l0.y + 2.f}, IM_COL32(220, 232, 240, 255), scale_lbl);

    // Selected cell live badge in bottom-right of 3D viewport
    if (has_rec && state.selected >= 0 && state.selected < int(session.scenario().cells.size())) {
        const std::string& sid = session.scenario().cells[state.selected].id;
        for (std::size_t i = 0; i < lifecycle.cell_ids().size(); ++i) {
            if (lifecycle.cell_ids()[i] == sid && i < rec.cell_temps_c.size()) {
                char cell_buf[128];
                std::snprintf(cell_buf, sizeof(cell_buf), "Selected %s:  %.1f C  |  SOH %.1f%%  |  R %.2f mOhm",
                              sid.c_str(), rec.cell_temps_c[i], rec.cell_soh[i], rec.cell_r_ohm[i] * 1000.f);
                const ImVec2 csz = ImGui::CalcTextSize(cell_buf);
                const ImVec2 c0{origin.x + size.x - csz.x - 28.f, origin.y + size.y - 36.f};
                dl->AddRectFilled(c0, {origin.x + size.x - 12.f, origin.y + size.y - 12.f}, IM_COL32(12, 18, 24, 210), 4.f);
                dl->AddText({c0.x + 8.f, c0.y + 4.f}, IM_COL32(232, 244, 250, 255), cell_buf);
                break;
            }
        }
    }
}

void ViewerWindow::draw_lifecycle_charts() {
    ensure_lifecycle_bound();
    auto& io = ImGui::GetIO();
    const float bottom = layout.bottom;
    ImGui::SetNextWindowPos({0, io.DisplaySize.y - bottom});
    ImGui::SetNextWindowSize({io.DisplaySize.x, bottom});
    ImGui::Begin("lifecycle_charts", nullptr, fixed | ImGuiWindowFlags_NoScrollbar);

    // --- Transport & Escalation Row ---
    const bool done = lifecycle.finished(lifecycle_cfg);
    if (lifecycle_running) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.52f, 0.35f, 0.14f, 1.f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.64f, 0.43f, 0.18f, 1.f));
        if (ImGui::Button("PAUSE  [Space]", {140.f, 0.f}))
            lifecycle_running = false;
        ImGui::PopStyleColor(2);
    } else {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.12f, 0.42f, 0.46f, 1.f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.16f, 0.52f, 0.56f, 1.f));
        if (ImGui::Button(done ? "RE-RUN CYCLES" : "RUN CYCLES", {140.f, 0.f})) {
            if (done || lifecycle_session_escalated) {
                reset_lifecycle_view(/*randomize_seed=*/true);
            }
            lifecycle_running = true;
        }
        ImGui::PopStyleColor(2);
    }
    ImGui::SameLine();
    if (ImGui::Button("Reset")) {
        reset_lifecycle_view(/*randomize_seed=*/true);
        lifecycle_status_msg.clear();
    }
    ImGui::SameLine();
    ImGui::SetNextItemWidth(130.f);
    ImGui::SliderFloat("Speed", &lifecycle_speed_cps, 10.f, 500.f, "%.0f cyc/s", ImGuiSliderFlags_Logarithmic);
    ImGui::SameLine();

    const int n_hist = int(lifecycle.history().size());
    int scrub_cycle = (n_hist > 0 && lifecycle_view_index >= 0) ? (lifecycle_view_index + 1) : 0;
    ImGui::SetNextItemWidth(std::max(140.f, io.DisplaySize.x - 860.f));
    ImGui::BeginDisabled(n_hist == 0);
    if (ImGui::SliderInt("##cycle_scrub", &scrub_cycle, 1, std::max(1, n_hist), "Cycle %d")) {
        lifecycle_running = false;
        apply_lifecycle_frame(scrub_cycle - 1);
    }
    ImGui::EndDisabled();

    ImGui::SameLine();
    ImGui::Checkbox("Auto-3D on Runaway", &lifecycle_cfg.auto_escalate_to_3d);
    ImGui::SameLine();
    const bool triggered = lifecycle.runaway_triggered();
    const float pulse = triggered ? (0.80f + 0.20f * std::sin(float(ImGui::GetTime() * 7.0))) : 1.0f;
    ImGui::PushStyleColor(ImGuiCol_Button,
                          triggered ? ImVec4(0.76f * pulse, 0.19f, 0.16f, 1.f) : ImVec4(0.24f, 0.17f, 0.13f, 1.f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered,
                          triggered ? ImVec4(0.88f, 0.24f, 0.20f, 1.f) : ImVec4(0.38f, 0.24f, 0.15f, 1.f));
    ImGui::PushStyleColor(ImGuiCol_Text,
                          triggered ? ImVec4(1.0f, 0.96f, 0.94f, 1.f) : ImVec4(1.0f, 0.67f, 0.30f, 1.f));
    if (ImGui::Button("ESCALATE TO 3D CUDA ->", {205.f, 0.f})) {
        const int target_idx = (lifecycle_view_index >= 0) ? lifecycle_view_index : std::max(0, n_hist - 1);
        escalate_lifecycle_to_3d(target_idx);
    }
    ImGui::PopStyleColor(3);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Transfer aged cell temperatures and SOH into the 3D CUDA thermal runaway solver (elevates culprit cell to internal-short onset to test pack cascade).");

    // --- 4 Synchronized Telemetry Plots ---
    const auto& hist = lifecycle.history();
    std::vector<float> cycles, t_max, t_sensor, t_fluid, i_chg, soh, risk, fluid_hp;
    std::vector<float> l_sei, l_plate, l_elec, l_lam;
    cycles.reserve(hist.size());
    t_max.reserve(hist.size());
    t_sensor.reserve(hist.size());
    t_fluid.reserve(hist.size());
    i_chg.reserve(hist.size());
    soh.reserve(hist.size());
    risk.reserve(hist.size());
    fluid_hp.reserve(hist.size());
    l_sei.reserve(hist.size());
    l_plate.reserve(hist.size());
    l_elec.reserve(hist.size());
    l_lam.reserve(hist.size());
    float max_mech_loss = 5.f;
    for (const auto& r : hist) {
        cycles.push_back(float(r.cycle));
        t_max.push_back(r.t_max_c);
        t_sensor.push_back(r.t_sensor_c);
        t_fluid.push_back(r.t_fluid_out_c);
        i_chg.push_back(r.i_charge_a);
        soh.push_back(r.min_soh_pct);
        risk.push_back(r.max_risk_pct);
        fluid_hp.push_back(r.fluid_health_pct);
        l_sei.push_back(r.loss_sei_pct);
        l_plate.push_back(r.loss_plating_pct);
        l_elec.push_back(r.loss_electrolyte_pct);
        l_lam.push_back(r.loss_lam_pct);
        max_mech_loss = std::max({max_mech_loss, r.loss_sei_pct, r.loss_plating_pct, r.loss_electrolyte_pct, r.loss_lam_pct});
    }

    const float x_max = float(std::max(100, std::max(lifecycle_cfg.max_cycles, int(hist.size()))));
    const float playhead_x = (lifecycle_view_index >= 0 && lifecycle_view_index < int(hist.size()))
                                 ? float(hist[lifecycle_view_index].cycle)
                                 : -1.f;
    const float plot_h = std::max(120.f, ImGui::GetContentRegionAvail().y - 4.f);
    const float plot_w = (ImGui::GetContentRegionAvail().x - 24.f) / 4.f;
    const int n = int(cycles.size());

    // Plot 1: Temperatures & BMS Threshold
    float y_t_min = std::min(15.f, lifecycle_cfg.inlet_temp_c - 5.f);
    float y_t_max = std::max(72.f, lifecycle_cfg.bms_cutoff_c + 12.f);
    for (float v : t_max) y_t_max = std::max(y_t_max, v + 8.f);
    for (float v : t_fluid) y_t_min = std::min(y_t_min, v - 4.f);
    if (ImPlot::BeginPlot("Temperatures (C)", {plot_w, plot_h}, ImPlotFlags_NoMenus)) {
        ImPlot::SetupLegend(ImPlotLocation_NorthWest, ImPlotLegendFlags_Horizontal);
        ImPlot::SetupAxes("Cycle", "C", ImPlotAxisFlags_None, ImPlotAxisFlags_None);
        ImPlot::SetupAxisLimits(ImAxis_X1, 0.0, double(x_max), ImPlotCond_Always);
        ImPlot::SetupAxisLimits(ImAxis_Y1, double(y_t_min), double(y_t_max), ImPlotCond_Always);
        if (n > 0) {
            ImPlot::PushStyleColor(ImPlotCol_Line, ImVec4(1.0f, 0.44f, 0.24f, 1.f));
            ImPlot::PlotLine("T_max", cycles.data(), t_max.data(), n);
            ImPlot::PopStyleColor();
            ImPlot::PushStyleColor(ImPlotCol_Line, ImVec4(0.95f, 0.84f, 0.30f, 1.f));
            ImPlot::PlotLine("T_sensor", cycles.data(), t_sensor.data(), n);
            ImPlot::PopStyleColor();
            ImPlot::PushStyleColor(ImPlotCol_Line, ImVec4(0.24f, 0.78f, 0.96f, 1.f));
            ImPlot::PlotLine("Fluid out", cycles.data(), t_fluid.data(), n);
            ImPlot::PopStyleColor();
        }
        const float tx[2] = {0.f, x_max};
        const float ty[2] = {lifecycle_cfg.bms_cutoff_c, lifecycle_cfg.bms_cutoff_c};
        ImPlot::PushStyleColor(ImPlotCol_Line, ImVec4(0.95f, 0.28f, 0.25f, 0.75f));
        ImPlot::PlotLine("Cutoff", tx, ty, 2);
        ImPlot::PopStyleColor();
        if (playhead_x > 0.f) {
            const float px[2] = {playhead_x, playhead_x};
            const float py[2] = {-20.f, 220.f};
            ImPlot::PushStyleColor(ImPlotCol_Line, ImVec4(1.f, 1.f, 1.f, 0.55f));
            ImPlot::PlotLine("##ph1", px, py, 2);
            ImPlot::PopStyleColor();
        }
        ImPlot::EndPlot();
    }
    ImGui::SameLine();

    // Plot 2: BMS Charge Current (A)
    if (ImPlot::BeginPlot("BMS Charge Current (A)", {plot_w, plot_h}, ImPlotFlags_NoMenus)) {
        ImPlot::SetupLegend(ImPlotLocation_NorthWest, ImPlotLegendFlags_Horizontal);
        ImPlot::SetupAxes("Cycle", "A", ImPlotAxisFlags_None, ImPlotAxisFlags_None);
        ImPlot::SetupAxisLimits(ImAxis_X1, 0.0, double(x_max), ImPlotCond_Always);
        ImPlot::SetupAxisLimits(ImAxis_Y1, -10.0, double(std::max(50.f, lifecycle_cfg.charge_current_a * 1.15f)),
                                ImPlotCond_Always);
        if (n > 0) {
            ImPlot::PushStyleColor(ImPlotCol_Fill, ImVec4(0.18f, 0.78f, 0.72f, 0.24f));
            ImPlot::PlotShaded("I_BMS", cycles.data(), i_chg.data(), n, 0.0);
            ImPlot::PopStyleColor();
            ImPlot::PushStyleColor(ImPlotCol_Line, ImVec4(0.24f, 0.90f, 0.84f, 1.f));
            ImPlot::PlotLine("I_BMS", cycles.data(), i_chg.data(), n);
            ImPlot::PopStyleColor();
        }
        if (playhead_x > 0.f) {
            const float px[2] = {playhead_x, playhead_x};
            const float py[2] = {0.f, lifecycle_cfg.charge_current_a * 1.2f};
            ImPlot::PushStyleColor(ImPlotCol_Line, ImVec4(1.f, 1.f, 1.f, 0.55f));
            ImPlot::PlotLine("##ph2", px, py, 2);
            ImPlot::PopStyleColor();
        }
        ImPlot::EndPlot();
    }
    ImGui::SameLine();

    // Plot 3: Aging (SOH %) & Runaway Risk (%)
    if (ImPlot::BeginPlot("Aging (SOH) & Runaway Risk (%)", {plot_w, plot_h}, ImPlotFlags_NoMenus)) {
        ImPlot::SetupLegend(ImPlotLocation_NorthWest, ImPlotLegendFlags_Horizontal);
        ImPlot::SetupAxes("Cycle", "%", ImPlotAxisFlags_None, ImPlotAxisFlags_None);
        ImPlot::SetupAxisLimits(ImAxis_X1, 0.0, double(x_max), ImPlotCond_Always);
        ImPlot::SetupAxisLimits(ImAxis_Y1, -2.0, 105.0, ImPlotCond_Always);
        if (n > 0) {
            ImPlot::PushStyleColor(ImPlotCol_Line, ImVec4(0.32f, 0.88f, 0.52f, 1.f));
            ImPlot::PlotLine("SOH %", cycles.data(), soh.data(), n);
            ImPlot::PopStyleColor();
            if (hist.back().fluid_is_liquid) {
                ImPlot::PushStyleColor(ImPlotCol_Line, ImVec4(0.24f, 0.78f, 0.96f, 0.85f));
                ImPlot::PlotLine("Fluid %", cycles.data(), fluid_hp.data(), n);
                ImPlot::PopStyleColor();
            }
            ImPlot::PushStyleColor(ImPlotCol_Fill, ImVec4(0.95f, 0.26f, 0.22f, 0.22f));
            ImPlot::PlotShaded("Risk %", cycles.data(), risk.data(), n, 0.0);
            ImPlot::PopStyleColor();
            ImPlot::PushStyleColor(ImPlotCol_Line, ImVec4(0.96f, 0.34f, 0.26f, 1.f));
            ImPlot::PlotLine("Risk %", cycles.data(), risk.data(), n);
            ImPlot::PopStyleColor();
        }
        if (playhead_x > 0.f) {
            const float px[2] = {playhead_x, playhead_x};
            const float py[2] = {0.f, 105.f};
            ImPlot::PushStyleColor(ImPlotCol_Line, ImVec4(1.f, 1.f, 1.f, 0.55f));
            ImPlot::PlotLine("##ph3", px, py, 2);
            ImPlot::PopStyleColor();
        }
        ImPlot::EndPlot();
    }
    ImGui::SameLine();

    // Plot 4: Decomposed Degradation Sources (% Capacity Loss)
    if (ImPlot::BeginPlot("Degradation Sources (% Loss) [?]", {plot_w, plot_h}, ImPlotFlags_NoMenus)) {
        ImPlot::SetupLegend(ImPlotLocation_NorthWest, ImPlotLegendFlags_Horizontal);
        ImPlot::SetupAxes("Cycle", "% loss", ImPlotAxisFlags_None, ImPlotAxisFlags_None);
        ImPlot::SetupAxisLimits(ImAxis_X1, 0.0, double(x_max), ImPlotCond_Always);
        ImPlot::SetupAxisLimits(ImAxis_Y1, 0.0, double(max_mech_loss * 1.25f), ImPlotCond_Always);
        if (n > 0) {
            ImPlot::PushStyleColor(ImPlotCol_Line, ImVec4(0.32f, 0.88f, 0.64f, 1.f));
            ImPlot::PlotLine("SEI", cycles.data(), l_sei.data(), n);
            ImPlot::PopStyleColor();
            ImPlot::PushStyleColor(ImPlotCol_Line, ImVec4(0.36f, 0.72f, 1.00f, 1.f));
            ImPlot::PlotLine("Plating", cycles.data(), l_plate.data(), n);
            ImPlot::PopStyleColor();
            ImPlot::PushStyleColor(ImPlotCol_Line, ImVec4(1.00f, 0.54f, 0.24f, 1.f));
            ImPlot::PlotLine("Elec", cycles.data(), l_elec.data(), n);
            ImPlot::PopStyleColor();
            ImPlot::PushStyleColor(ImPlotCol_Line, ImVec4(0.86f, 0.58f, 0.96f, 1.f));
            ImPlot::PlotLine("LAM", cycles.data(), l_lam.data(), n);
            ImPlot::PopStyleColor();
        }
        if (playhead_x > 0.f) {
            const float px[2] = {playhead_x, playhead_x};
            const float py[2] = {0.f, max_mech_loss * 1.3f};
            ImPlot::PushStyleColor(ImPlotCol_Line, ImVec4(1.f, 1.f, 1.f, 0.55f));
            ImPlot::PlotLine("##ph4", px, py, 2);
            ImPlot::PopStyleColor();
        }
        ImPlot::EndPlot();
        if (ImGui::IsItemHovered()) {
            ImGui::BeginTooltip();
            ImGui::TextColored({0.46f, 0.88f, 0.82f, 1.f}, "CALIBRATED ON OPEN DATASETS:");
            ImGui::BulletText("Total SOH: Wang 2011 LFP / Kollmeyer A123 / Oxford / KIT HG2 / Samsung 30T");
            ImGui::BulletText("Cold Li-Plating: KIT LG HG2 (228 cells, 0/10/25/40 C x 0.33-1.67C)");
            ImGui::BulletText("Electrolyte / Knee R_int: KIT HG2 R_10ms vs R_1s (61.9%%) + A123 OCV&R (3.8x)");
            ImGui::BulletText("LAM vs LLI share: Oxford Kokam 8-cell C/18 DVA (13.5%%; transfer to LFP)");
            ImGui::Spacing();
            ImGui::TextColored({1.0f, 0.72f, 0.32f, 1.f}, "UNVALIDATED ENGINEERING PRIORS ([est*] — need client test data):");
            ImGui::BulletText("Busbar oxidation (+dR): Arrhenius Al/Cu joint estimate (no open dataset)");
            ImGui::BulletText("Dielectric fluid (Health / BDV): Montsinger/IEC oil prior (needs TAN/BDV test)");
            ImGui::EndTooltip();
        }
    }

    ImGui::End();
}

} // namespace battery::ui
