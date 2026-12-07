#include "shared/form_fields.hpp"
#include "editor/editor_internal.hpp"
#include "battery_ui/initial_frame.hpp"
#include "battery_native/scenario_document.hpp"
#include "battery_native/contracts/experiment_contract.hpp"
#include "imgui.h"
#include "shared/viewport_input.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace battery::ui {
namespace {
struct DragEnvelope {
    std::string id;
    bool cylinder = false;
    std::array<double, 3> center{};
    double radius = 0.;
    std::array<double, 3> half{};
};

DragEnvelope envelope_from_model(const std::string& id, const std::array<double, 3>& center, const nlohmann::json& m) {
    DragEnvelope env;
    env.id = id;
    env.center = center;
    const auto& g = m.at("geometry");
    const auto& d = g.at("dimensions_m");
    const double shell_t = (m.contains("shell") && m.at("shell").is_object())
                               ? m.at("shell").value("thickness_m", 0.)
                               : 0.;
    env.cylinder = g.value("kind", "") == "cylinder";
    if (env.cylinder) {
        env.radius = d.at(0).get<double>() + shell_t;
        env.half = {env.radius, env.radius, 0.5 * d.at(1).get<double>() + shell_t};
    } else {
        env.half = {0.5 * d.at(0).get<double>() + shell_t,
                    0.5 * d.at(1).get<double>() + shell_t,
                    0.5 * d.at(2).get<double>() + shell_t};
    }
    return env;
}

std::vector<DragEnvelope> extract_battery_envelopes(const nlohmann::json& draft) {
    std::vector<DragEnvelope> out;
    const auto& bats = draft.at("assembly").at("batteries");
    const auto& models = draft.at("battery_models");
    out.reserve(bats.size());
    for (const auto& b : bats) {
        for (const auto& m : models) {
            if (m.at("id") == b.at("model_id") && m.at("revision") == b.at("model_revision")) {
                const auto& p = b.at("pose").at("position_m");
                out.push_back(envelope_from_model(
                    b.at("id").get<std::string>(),
                    {p.at(0).get<double>(), p.at(1).get<double>(), p.at(2).get<double>()}, m));
                break;
            }
        }
    }
    return out;
}

double pair_penetration(const DragEnvelope& a, const DragEnvelope& b) {
    const double dz_gap = std::abs(a.center[2] - b.center[2]) - (a.half[2] + b.half[2]);
    if (dz_gap >= 0.) return -dz_gap;
    double xy_gap = 0.;
    if (a.cylinder && b.cylinder) {
        xy_gap = std::hypot(a.center[0] - b.center[0], a.center[1] - b.center[1]) - (a.radius + b.radius);
    } else if (!a.cylinder && !b.cylinder) {
        const double dx_gap = std::abs(a.center[0] - b.center[0]) - (a.half[0] + b.half[0]);
        const double dy_gap = std::abs(a.center[1] - b.center[1]) - (a.half[1] + b.half[1]);
        xy_gap = std::max(dx_gap, dy_gap);
    } else {
        const auto& cyl = a.cylinder ? a : b;
        const auto& box = a.cylinder ? b : a;
        const double cx = std::clamp(cyl.center[0], box.center[0] - box.half[0], box.center[0] + box.half[0]);
        const double cy = std::clamp(cyl.center[1], box.center[1] - box.half[1], box.center[1] + box.half[1]);
        xy_gap = std::hypot(cyl.center[0] - cx, cyl.center[1] - cy) - cyl.radius;
    }
    return -std::max(xy_gap, dz_gap);
}

// Push candidate position smoothly out of any overlapping battery surface.
// Returns true if a clean non-overlapping position was found; sets blocked_by if contact occurred.
bool resolve_battery_overlap(std::array<double, 3>& pos, const DragEnvelope& moving_tpl,
                             const std::vector<DragEnvelope>& others, bool vertical_move,
                             std::string& blocked_by) {
    blocked_by.clear();
    constexpr double kClearance = 2e-5; // 0.02 mm surface separation margin
    DragEnvelope cur = moving_tpl;
    cur.center = pos;
    for (int iter = 0; iter < 8; ++iter) {
        bool pushed = false;
        for (const auto& o : others) {
            if (o.id == cur.id) continue;
            const double pen = pair_penetration(cur, o);
            if (pen <= 1e-6) continue;
            if (blocked_by.empty()) blocked_by = o.id;
            const double dz_pen = (cur.half[2] + o.half[2]) - std::abs(cur.center[2] - o.center[2]);
            if (vertical_move) {
                const double s = cur.center[2] >= o.center[2] ? 1. : -1.;
                cur.center[2] += s * (dz_pen + kClearance);
                pushed = true;
                continue;
            }
            if (cur.cylinder && o.cylinder) {
                double dx = cur.center[0] - o.center[0];
                double dy = cur.center[1] - o.center[1];
                double dist = std::hypot(dx, dy);
                const double min_d = cur.radius + o.radius + kClearance;
                if (dist < 1e-9) { dx = 1.; dy = 0.; dist = 1.; }
                cur.center[0] = o.center[0] + dx * (min_d / dist);
                cur.center[1] = o.center[1] + dy * (min_d / dist);
                pushed = true;
            } else if (!cur.cylinder && !o.cylinder) {
                const double dx_pen = (cur.half[0] + o.half[0]) - std::abs(cur.center[0] - o.center[0]);
                const double dy_pen = (cur.half[1] + o.half[1]) - std::abs(cur.center[1] - o.center[1]);
                if (dx_pen <= dy_pen) {
                    const double s = cur.center[0] >= o.center[0] ? 1. : -1.;
                    cur.center[0] += s * (dx_pen + kClearance);
                } else {
                    const double s = cur.center[1] >= o.center[1] ? 1. : -1.;
                    cur.center[1] += s * (dy_pen + kClearance);
                }
                pushed = true;
            } else {
                const bool cur_is_cyl = cur.cylinder;
                const auto& box = cur_is_cyl ? o : cur;
                const double sign_mult = cur_is_cyl ? 1. : -1.;
                const auto& cyl_c = cur_is_cyl ? cur.center : o.center;
                const double cyl_r = cur_is_cyl ? cur.radius : o.radius;
                const double cx = std::clamp(cyl_c[0], box.center[0] - box.half[0], box.center[0] + box.half[0]);
                const double cy = std::clamp(cyl_c[1], box.center[1] - box.half[1], box.center[1] + box.half[1]);
                double dx = cyl_c[0] - cx;
                double dy = cyl_c[1] - cy;
                double dist = std::hypot(dx, dy);
                if (dist > 1e-9) {
                    const double push = (cyl_r - dist) + kClearance;
                    cur.center[0] += sign_mult * (dx / dist) * push;
                    cur.center[1] += sign_mult * (dy / dist) * push;
                } else {
                    const double dx_pen = (cur.half[0] + o.half[0]) - std::abs(cur.center[0] - o.center[0]);
                    const double dy_pen = (cur.half[1] + o.half[1]) - std::abs(cur.center[1] - o.center[1]);
                    if (dx_pen <= dy_pen)
                        cur.center[0] += (cur.center[0] >= o.center[0] ? 1. : -1.) * (dx_pen + kClearance);
                    else
                        cur.center[1] += (cur.center[1] >= o.center[1] ? 1. : -1.) * (dy_pen + kClearance);
                }
                pushed = true;
            }
        }
        if (!pushed) break;
    }
    for (const auto& o : others) {
        if (o.id == cur.id) continue;
        if (pair_penetration(cur, o) > 5e-5) {
            blocked_by = o.id;
            return false;
        }
    }
    pos = cur.center;
    return true;
}

void shift_preview_battery(Scenario& scenario, VisualGeometry& geometry, const std::string& cell_id,
                           const std::array<double, 3>& delta) {
    if (delta[0] == 0. && delta[1] == 0. && delta[2] == 0.) return;
    for (std::size_t i = 0; i < scenario.cells.size(); ++i) {
        auto& c = scenario.cells[i];
        if (c.id == cell_id || c.shell_contents_id == cell_id) {
            c.position_m.x += delta[0];
            c.position_m.y += delta[1];
            c.position_m.z += delta[2];
            if (i < geometry.solid_proxies.size()) {
                geometry.solid_proxies[i].position_m.x += delta[0];
                geometry.solid_proxies[i].position_m.y += delta[1];
                geometry.solid_proxies[i].position_m.z += delta[2];
            }
        }
    }
}
} // namespace
void ExperimentEditor::Impl::refresh_preview() {
    if (preview_ready && appearance_only_change(preview_source, document.draft)) {
        auto compiled = preview_compiled;
        for (const auto* key : {"visual_objects", "visual_materials"})
            compiled["metadata"][key] = document.draft.value("metadata", nlohmann::json::object())
                                            .value(key, nlohmann::json::object());
        // Display edits do not compile the gas grid or allocate a new solver.
        const auto next = visual_geometry_from_json(compiled, preview_scenario);
        preview_geometry.solid_materials = next.solid_materials;
        preview_compiled = std::move(compiled);
        preview_source = document.draft;
        preview_revision = document.preview_revision();
        preview_updates.completed(preview_revision);
        preview_error.clear();
        preview_texture = 0;
        return;
    }
    auto compiled = document.compile();
    auto next = scenario_from_json(compiled);
    auto geometry = visual_geometry_from_json(compiled, next);
    auto mesh = build_thermal_mesh(next);
    auto frame = initial_preview_frame(next, mesh);
    // Renderer caches topology by address: invalidate it even when the voxel count is unchanged.
    if (renderer_ready)
        preview_renderer.destroy();
    renderer_ready = preview_renderer.init();
    if (!renderer_ready)
        throw std::runtime_error("Cannot initialize preview renderer");
    preview_scenario = std::move(next);
    preview_geometry = std::move(geometry);
    preview_ready = true;
    preview_mesh = std::move(mesh);
    preview_frame = std::move(frame);
    preview_source = document.draft;
    preview_compiled = std::move(compiled);
    preview_revision = document.preview_revision();
    preview_updates.completed(preview_revision);
    preview_error.clear();
    preview_texture = 0;
}
void ExperimentEditor::Impl::install_preview_result(PreviewResult result, std::uint64_t revision) {
    if (renderer_ready) preview_renderer.destroy();
    renderer_ready = preview_renderer.init();
    if (!renderer_ready) throw std::runtime_error("Cannot initialize preview renderer");
    preview_compiled = std::move(result.compiled);
    preview_scenario = std::move(result.scenario);
    preview_mesh = std::move(result.mesh);
    preview_frame = std::move(result.frame);
    preview_geometry = std::move(result.geometry);
    preview_source = nullptr;
    preview_revision = revision;
    preview_ready = true;
    preview_updates.completed(preview_revision);
    preview_error.clear();
    preview_texture = 0;
}
void ExperimentEditor::Impl::update_preview() {
    const auto now = ImGui::GetTime();
    preview_updates.observe(document.preview_revision(), now);
    if (preview_job.valid() && preview_job.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
        try {
            auto result = preview_job.get();
            if (!document.has_changes() && document.preview_revision() == preview_job_revision &&
                document.snapshot() == preview_job_source) {
                install_preview_result(std::move(result), preview_job_revision);
            } else preview_updates.reset();
        } catch (const std::exception& e) {
            if (document.preview_revision() == preview_job_revision && !document.has_changes() &&
                document.snapshot() == preview_job_source)
                preview_error = e.what();
            else preview_updates.reset();
        }
        preview_job_source.reset();
    }
    if (ImGui::IsAnyItemActive() || document.has_changes() || preview_job.valid() || edit_job.valid()) return;
    if (preview_ready && preview_revision == document.preview_revision()) return;
    if (!preview_updates.ready(now)) return;
    preview_updates.attempted();
    preview_job_source = document.snapshot();
    preview_job_revision = document.preview_revision();
    auto source = preview_job_source;
    preview_job = std::async(std::launch::async, [source] {
        PreviewResult result;
        result.compiled = compile_experiment(*source);
        result.scenario = scenario_from_json(result.compiled);
        result.geometry = visual_geometry_from_json(result.compiled, result.scenario);
        result.mesh = build_thermal_mesh(result.scenario);
        result.frame = initial_preview_frame(result.scenario, result.mesh);
        return result;
    });
}
void ExperimentEditor::Impl::draw_preview() {
    if (!preview_error.empty()) {
        ImGui::TextColored({1, .45f, .3f, 1}, "Preview cannot apply this draft:");
        ImGui::TextWrapped("%s", preview_error.c_str());
        if (preview_ready)
            form::hint("Showing the last valid state; correct the input or Undo.");
    }
    if (!preview_ready) {
        ImGui::TextWrapped("Preview builds automatically from a valid draft. No physical time is advanced.");
        return;
    }
    const bool stale = preview_revision != document.preview_revision();
    ImGui::TextColored(stale ? ImVec4{1, .65f, .2f, 1} : ImVec4{.3f, .9f, .7f, 1}, "%s",
                       stale ? "Updating scene..." : "INITIAL STATE");
    ImGui::SameLine();
    if (ImGui::SmallButton("Iso")) { camera.yaw = -.87f; camera.pitch = .60f; camera.distance = 1.5f; }
    ImGui::SameLine();
    if (ImGui::SmallButton("Top")) { camera.yaw = 0.f; camera.pitch = 1.38f; }
    ImGui::SameLine();
    if (ImGui::SmallButton("Front")) { camera.yaw = 0.f; camera.pitch = 0.05f; }
    ImGui::SameLine();
    if (ImGui::SmallButton("Side")) { camera.yaw = 1.57f; camera.pitch = 0.05f; }
    ImGui::Checkbox("Case##preview", &visual.show_enclosure);
    ImGui::SameLine();
    ImGui::Checkbox("Gas##preview", &visual.show_gas);
    ImGui::SameLine();
    ImGui::Checkbox("Heaters##preview", &visual.show_heaters);
    ImGui::SameLine();
    ImGui::Checkbox("Pads##preview", &visual.show_pads);
    ImGui::SameLine();
    ImGui::TextDisabled("| Drag cell: XY  Alt: Z  Shift: 1mm");
    const auto origin = ImGui::GetCursorScreenPos(), size = ImGui::GetContentRegionAvail();
    const int w = std::max(64, int(size.x)), h = std::max(64, int(size.y));
    int index = -1;
    for (std::size_t i = 0; i < preview_scenario.cells.size(); ++i)
        if (preview_scenario.cells[i].id == selected)
            index = int(i);
    auto preview_settings = visual;
    if (place_case_opening) {
        preview_settings.show_enclosure = true;
        preview_settings.enclosure_opacity = std::max(.2f, visual.enclosure_opacity);
    }
    if (!preview_texture || preview_width != w || preview_height != h || preview_selected != index ||
        rendered_camera != camera || rendered_visual != preview_settings) {
        preview_texture = preview_renderer.render(w, h, preview_scenario, preview_mesh, preview_frame,
                                                  preview_geometry, camera, preview_settings, index);
        preview_width = w;
        preview_height = h;
        preview_selected = index;
        rendered_camera = camera;
        rendered_visual = preview_settings;
    }
    const auto input = orbit_viewport(ImTextureID(preview_texture), {float(w), float(h)});
    auto* overlay = ImGui::GetWindowDrawList();
    auto draw_banner = [&](const char* text, ImU32 bg, ImU32 fg) {
        const auto ts = ImGui::CalcTextSize(text);
        const ImVec2 p0{origin.x + 12.f, origin.y + 10.f};
        const ImVec2 p1{std::min(origin.x + float(w) - 12.f, p0.x + ts.x + 20.f), p0.y + ts.y + 12.f};
        overlay->AddRectFilled(p0, p1, bg, 5.f);
        overlay->AddText({p0.x + 10.f, p0.y + 6.f}, fg, text);
    };
    if (place_case_opening) {
        draw_banner("OPENING MODE: Click a case wall to place opening (Esc cancels)",
                    IM_COL32(18, 92, 118, 230), IM_COL32(235, 250, 255, 255));
    } else if (placement_tool == 1) {
        draw_banner("PLACE CELL: Click on 3D scene to place new cell (Esc cancels)",
                    IM_COL32(18, 108, 86, 230), IM_COL32(235, 255, 246, 255));
    } else if (placement_tool == 2) {
        draw_banner("PLACE HEATER: Click on a battery to attach heater (Esc cancels)",
                    IM_COL32(138, 78, 18, 230), IM_COL32(255, 246, 230, 255));
    } else if (!scene_drag_cell.empty()) {
        char buf[192];
        if (!scene_drag_blocked_by.empty()) {
            std::snprintf(buf, sizeof(buf),
                          "Moving %s: X=%.1f Y=%.1f Z=%.1f mm  (contact with %s — no overlap)",
                          scene_drag_cell.c_str(), scene_drag_current_pos[0] * 1000.,
                          scene_drag_current_pos[1] * 1000., scene_drag_current_pos[2] * 1000.,
                          scene_drag_blocked_by.c_str());
            draw_banner(buf, IM_COL32(138, 82, 18, 232), IM_COL32(255, 246, 228, 255));
        } else {
            std::snprintf(buf, sizeof(buf),
                          "Moving %s: X=%.1f Y=%.1f Z=%.1f mm  [Shift: 1mm | Alt: Z]",
                          scene_drag_cell.c_str(), scene_drag_current_pos[0] * 1000.,
                          scene_drag_current_pos[1] * 1000., scene_drag_current_pos[2] * 1000.);
            draw_banner(buf, IM_COL32(28, 76, 126, 230), IM_COL32(235, 246, 255, 255));
        }
    }
    const auto& io = ImGui::GetIO();
    const float px = io.MousePos.x - origin.x, py = io.MousePos.y - origin.y;
    const auto battery_at_drop = [&]() -> std::string {
        const int hit = preview_renderer.pick_cell(px, py, w, h, preview_scenario, camera,
                                                   &preview_geometry, &visual, false);
        if (hit < 0) return {};
        const auto& c = preview_scenario.cells[hit];
        const auto id = c.shell_contents_id.empty() ? c.id : c.shell_contents_id;
        for (const auto& b : document.draft.at("assembly").at("batteries"))
            if (b.at("id") == id) return id;
        return {};
    };
    if (ImGui::IsItemHovered() && scene_drag_cell.empty() && placement_tool == 0 && !place_case_opening && !stale) {
        hovered_cell_id = battery_at_drop();
        if (!hovered_cell_id.empty())
            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeAll);
    } else if (scene_drag_cell.empty()) {
        hovered_cell_id.clear();
    }
    if (!selected.empty() || !hovered_cell_id.empty()) {
        const std::string badge = !hovered_cell_id.empty()
            ? ("Drag to move " + hovered_cell_id + "  (Alt: Z, Shift: 1mm)")
            : ("Selected: " + selected);
        const auto ts = ImGui::CalcTextSize(badge.c_str());
        const ImVec2 p0{origin.x + 12.f, origin.y + float(h) - ts.y - 18.f};
        overlay->AddRectFilled(p0, {p0.x + ts.x + 16.f, p0.y + ts.y + 10.f}, IM_COL32(10, 16, 24, 195), 4.f);
        overlay->AddText({p0.x + 8.f, p0.y + 5.f}, IM_COL32(185, 225, 235, 255), badge.c_str());
    }
    const auto place_battery_at_cursor = [&](std::size_t index) {
        const auto& cells = document.draft.at("assembly").at("batteries");
        const double z = cells.empty() ? 0. : cells.front().at("pose").at("position_m").at(2).get<double>();
        Vec3 point;
        if (!preview_renderer.pick_horizontal_plane(px, py, w, h, preview_scenario, camera, z, point))
            throw std::runtime_error("Cannot place battery at this camera angle");
        std::array<double, 3> pos{point.x, point.y, point.z};
        const auto envs = extract_battery_envelopes(document.draft);
        const auto& presets = battery_catalog.entries();
        const bool existing = index == std::numeric_limits<std::size_t>::max();
        const nlohmann::json* target_model = nullptr;
        if (!existing && index < presets.size()) {
            target_model = &presets[index].model;
        } else if (!cells.empty()) {
            const auto& ref = cells.front();
            for (const auto& m : document.draft.at("battery_models"))
                if (m.at("id") == ref.at("model_id") && m.at("revision") == ref.at("model_revision"))
                    target_model = &m;
        }
        if (target_model) {
            auto candidate_env = envelope_from_model("__new__", pos, *target_model);
            std::string blocked;
            if (!resolve_battery_overlap(pos, candidate_env, envs, false, blocked))
                throw std::runtime_error("Cannot place battery here: overlaps " + blocked);
        }
        place_catalog_battery(index, {pos[0], pos[1], pos[2]});
    };
    if (ImGui::BeginDragDropTarget()) {
        try {
            if (const auto* payload = ImGui::AcceptDragDropPayload("BATTERY_CATALOG")) {
                if (stale) throw std::runtime_error("Wait for the preview to update before placing a battery");
                if (payload->DataSize != sizeof(std::size_t)) throw std::runtime_error("Invalid battery tool");
                const auto index = *static_cast<const std::size_t*>(payload->Data);
                place_battery_at_cursor(index);
            }
            if (ImGui::AcceptDragDropPayload("BATTERY_HEATER")) {
                if (stale) throw std::runtime_error("Wait for the preview to update before placing a heater");
                const auto target = battery_at_drop();
                if (target.empty()) throw std::runtime_error("Drop the heater onto a battery");
                place_heater(target);
            }
        } catch (const std::exception& e) {
            catalog_apply_error = message = e.what();
        }
        ImGui::EndDragDropTarget();
    }
    if (ImGui::IsItemActive() && ImGui::IsMouseClicked(ImGuiMouseButton_Left) &&
        placement_tool == 0 && !place_case_opening && !stale) {
        scene_drag_cell = battery_at_drop();
        if (!scene_drag_cell.empty()) {
            selected = scene_drag_cell;
            case_opening_selection.id.clear();
            scene_drag_moved = false;
            scene_drag_applied_delta = {0., 0., 0.};
            scene_drag_blocked_by.clear();
            scene_drag_start_mouse_y = py;
            for (const auto& b : document.draft.at("assembly").at("batteries")) {
                if (b.at("id") != scene_drag_cell) continue;
                const auto& p = b.at("pose").at("position_m");
                scene_drag_start_pos = {p.at(0).get<double>(), p.at(1).get<double>(), p.at(2).get<double>()};
                scene_drag_current_pos = scene_drag_start_pos;
                Vec3 grab;
                if (preview_renderer.pick_horizontal_plane(px, py, w, h, preview_scenario, camera,
                                                           scene_drag_start_pos[2], grab))
                    scene_drag_grab_offset = {scene_drag_start_pos[0] - grab.x, scene_drag_start_pos[1] - grab.y};
                else
                    scene_drag_grab_offset = {0., 0.};
                break;
            }
        }
    }
    if (!scene_drag_cell.empty() && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        const auto delta_px = ImGui::GetMouseDragDelta(ImGuiMouseButton_Left);
        if (delta_px.x * delta_px.x + delta_px.y * delta_px.y >= 9.f) {
            scene_drag_moved = true;
            std::array<double, 3> candidate = scene_drag_current_pos;
            const bool vertical = io.KeyAlt;
            bool have_target = false;
            if (vertical) {
                const double scale_m_per_px = 0.0005 * std::max(0.4, double(camera.distance));
                candidate = {scene_drag_current_pos[0], scene_drag_current_pos[1],
                             scene_drag_start_pos[2] - (py - scene_drag_start_mouse_y) * scale_m_per_px};
                have_target = true;
            } else {
                Vec3 point;
                if (preview_renderer.pick_horizontal_plane(px, py, w, h, preview_scenario, camera,
                                                           scene_drag_current_pos[2], point)) {
                    candidate = {point.x + scene_drag_grab_offset[0], point.y + scene_drag_grab_offset[1],
                                 scene_drag_current_pos[2]};
                    have_target = true;
                }
            }
            if (have_target) {
                if (io.KeyShift) {
                    for (int k = 0; k < 3; ++k)
                        candidate[k] = std::round(candidate[k] * 1000.) * 0.001;
                }
                const auto envs = extract_battery_envelopes(document.draft);
                const DragEnvelope* moving = nullptr;
                for (const auto& e : envs)
                    if (e.id == scene_drag_cell) { moving = &e; break; }
                std::string blocked;
                bool ok = true;
                if (moving)
                    ok = resolve_battery_overlap(candidate, *moving, envs, vertical, blocked);
                scene_drag_blocked_by = blocked;
                if (ok) {
                    scene_drag_current_pos = candidate;
                    const std::array<double, 3> target_delta{
                        scene_drag_current_pos[0] - scene_drag_start_pos[0],
                        scene_drag_current_pos[1] - scene_drag_start_pos[1],
                        scene_drag_current_pos[2] - scene_drag_start_pos[2]};
                    const std::array<double, 3> step_delta{
                        target_delta[0] - scene_drag_applied_delta[0],
                        target_delta[1] - scene_drag_applied_delta[1],
                        target_delta[2] - scene_drag_applied_delta[2]};
                    if (std::abs(step_delta[0]) > 1e-9 || std::abs(step_delta[1]) > 1e-9 ||
                        std::abs(step_delta[2]) > 1e-9) {
                        shift_preview_battery(preview_scenario, preview_geometry, scene_drag_cell, step_delta);
                        scene_drag_applied_delta = target_delta;
                        preview_texture = 0; // instant 60fps redraw!
                    }
                }
            }
        }
    }
    if (!scene_drag_cell.empty() && ImGui::IsKeyPressed(ImGuiKey_Escape)) {
        shift_preview_battery(preview_scenario, preview_geometry, scene_drag_cell,
                              {-scene_drag_applied_delta[0], -scene_drag_applied_delta[1], -scene_drag_applied_delta[2]});
        scene_drag_applied_delta = {0., 0., 0.};
        scene_drag_cell.clear();
        scene_drag_blocked_by.clear();
        scene_drag_moved = false;
        preview_texture = 0;
    }
    if (!scene_drag_cell.empty() && !ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        if (scene_drag_moved && !stale) {
            const bool changed_pos =
                std::abs(scene_drag_current_pos[0] - scene_drag_start_pos[0]) > 1e-9 ||
                std::abs(scene_drag_current_pos[1] - scene_drag_start_pos[1]) > 1e-9 ||
                std::abs(scene_drag_current_pos[2] - scene_drag_start_pos[2]) > 1e-9;
            if (changed_pos) {
                for (auto& b : document.draft["assembly"]["batteries"]) {
                    if (b.at("id") != scene_drag_cell) continue;
                    document.field_changed("pose.position_m");
                    b["pose"]["position_m"] = {scene_drag_current_pos[0], scene_drag_current_pos[1],
                                               scene_drag_current_pos[2]};
                    selected = scene_drag_cell;
                    message = io.KeyShift ? "Battery moved (1 mm snap); review its contacts and wiring."
                                          : "Battery moved; review its contacts and wiring.";
                    break;
                }
            }
        }
        scene_drag_cell.clear();
        scene_drag_blocked_by.clear();
        scene_drag_moved = false;
        scene_drag_applied_delta = {0., 0., 0.};
    }
    if (scene_drag_cell.empty()) {
        camera.yaw -= input.dx * .008f;
        camera.pitch = std::clamp(camera.pitch + input.dy * .008f, -1.4f, 1.4f);
    }
    camera.distance = std::clamp(camera.distance * std::exp(-input.wheel * .1f), .55f, 6.f);
    if (input.clicked) {
        if (placement_tool != 0 && !place_case_opening) {
            try {
                if (stale) throw std::runtime_error("Scene is still updating");
                if (placement_tool == 1) place_battery_at_cursor(tool_use_existing_model
                    ? std::numeric_limits<std::size_t>::max() : catalog_preset_index);
                else {
                    const auto target = battery_at_drop();
                    if (target.empty()) throw std::runtime_error("Select a battery for the heater");
                    place_heater(target);
                }
                placement_tool = 0;
            } catch (const std::exception& e) { catalog_apply_error = message = e.what(); }
            return;
        }
        if (place_case_opening) {
            Vec3 point;
            const int wall =
                preview_renderer.pick_case_surface(io.MousePos.x - origin.x, io.MousePos.y - origin.y, w, h,
                                                   preview_scenario, camera, preview_geometry, point);
            if (wall >= 0 && !stale)
                place_opening_at(wall, point);
            else {
                case_opening_error =
                    stale ? "Wait for preview to update before placing an opening." : "Click a case wall.";
                message = case_opening_error;
            }
            return;
        }
        const auto hit =
            preview_renderer.pick_cell(io.MousePos.x - origin.x, io.MousePos.y - origin.y, w, h,
                                       preview_scenario, camera, &preview_geometry, &visual, io.KeyAlt);
        if (hit >= 0) {
            const auto& c = preview_scenario.cells[hit];
            selected = c.shell_contents_id.empty() ? c.id : c.shell_contents_id;
            case_opening_selection.id.clear();
        }
    }
}
} // namespace battery::ui
