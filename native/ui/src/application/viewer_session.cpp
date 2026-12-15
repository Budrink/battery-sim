#include "battery_ui/viewer_session.hpp"
#include "battery_native/scenario_document.hpp"
#include "battery_ui/initial_frame.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <filesystem>
#include <set>

namespace battery::ui {
namespace {
std::vector<int> battery_indices(const Scenario& scenario) {
    std::vector<int> result;
    for (std::size_t i = 0; i < scenario.cells.size(); ++i)
        if (scenario.cells[i].is_battery)
            result.push_back(int(i));
    if (result.empty())
        throw std::runtime_error("Scene has no batteries");
    return result;
}
} // namespace
ViewerSession::ViewerSession(const viewer::Options& options)
    : run_(options.run), source_path_(options.scenario_path) {
    playback.paused = options.paused;
    if (!options.replay_path.empty()) {
        replay_ = std::make_unique<VisualReplay>(options.replay_path);
        recording_path_ = std::filesystem::absolute(options.replay_path).string();
        source_path_ = replay_->scenario_path();
        run_ = {replay_->mesh_scale(), replay_->isothermal()};
    }
    document_ = load_scenario_document(source_path_);
    const auto& document = document_;
    scenario_ = configure_run(scenario_from_json(document), run_);
    batteries_ = battery_indices(scenario_);
    geometry_ = visual_geometry_from_json(document, scenario_);
    if ((options.editor || options.lifecycle) && !replay_) {
        mesh_ = build_thermal_mesh(scenario_);
        frame_ = initial_preview_frame(scenario_, mesh_);
        duration_ = scenario_.settings.duration_s;
        time_ = 0.;
        playback.paused = true;
        return; // editor/lifecycle startup: no CUDA solver before Run / Escalate
    }
    if (replay_)
        mesh_ = build_thermal_mesh(scenario_);
    else {
        simulation_ = std::make_unique<Simulation>(scenario_);
        mesh_ = simulation_->thermal_mesh();
    }
    duration_ = replay_ ? replay_->times().back() : scenario_.settings.duration_s;
    time_ = replay_ ? std::clamp(options.start_time_s, replay_->times().front(), duration_)
                    : simulation_->time_s();
    update_last_spent_time();
    refresh_frame();
}
ViewerSession::~ViewerSession() { resume_tracking(); stop_recording(); }
void ViewerSession::update_last_spent_time() {
    last_spent_time_ = -1;
    if (replay_) {
        std::set<std::string> completed;
        for (const auto& event : replay_->events())
            if (event.kind == "runaway_complete") {
                completed.insert(event.entity_id);
                last_spent_time_ = std::max(last_spent_time_, event.time_s);
            }
        if (completed.size() != batteries_.size())
            last_spent_time_ = -1;
    }
}
void ViewerSession::refresh_frame() {
    if (replay_) frame_ = replay_->sample(time_, scenario_, mesh_);
    else if (simulation_) frame_ = capture_owned_visual_frame(*simulation_);
    observation_age_s_=0;
    record_frame();
}
void ViewerSession::pause_for_editor() {
    resume_tracking();
    playback.paused = true;
    timing_.running = false;
    if (has_session() && frame_.time_s != time_) refresh_frame();
}
void ViewerSession::stop() {
    resume_tracking();
    stop_recording();
    playback.paused = true;
    timing_.running = false;
    // frame_ already owns CPU samples. No readback is required to destroy a run.
    simulation_.reset();
    replay_.reset();
    time_ = frame_.time_s;
}
bool ViewerSession::start_snapshot(const nlohmann::json& document) {
    stop();
    try {
        auto next = configure_run(scenario_from_json(document), run_);
        auto indices = battery_indices(next);
        auto geometry = visual_geometry_from_json(document, next);
        auto simulation = std::make_unique<Simulation>(next);
        auto frame = capture_owned_visual_frame(*simulation);
        auto mesh = simulation->thermal_mesh();
        document_ = document;
        scenario_ = std::move(next);
        geometry_ = std::move(geometry);
        mesh_ = std::move(mesh);
        simulation_ = std::move(simulation);
        frame_ = std::move(frame);
        batteries_ = std::move(indices);
        replay_.reset();
        time_ = 0;
        observation_age_s_ = 0;
        duration_ = scenario_.settings.duration_s;
        last_spent_time_ = -1;
        all_spent_paused_ = false;
        timing_ = {};
        error_.clear();
        playback.paused = false;
        ++generation_;
        return true;
    } catch (const std::exception& e) {
        stop();
        error_ = e.what();
        playback.paused = true;
        return false;
    }
}
bool ViewerSession::load_preview_document(const nlohmann::json& document) {
    stop();
    try {
        auto next = configure_run(scenario_from_json(document), run_);
        auto indices = battery_indices(next);
        auto geometry = visual_geometry_from_json(document, next);
        auto mesh = build_thermal_mesh(next);
        auto frame = initial_preview_frame(next, mesh);
        document_ = document;
        scenario_ = std::move(next);
        geometry_ = std::move(geometry);
        mesh_ = std::move(mesh);
        simulation_.reset();
        frame_ = std::move(frame);
        batteries_ = std::move(indices);
        replay_.reset();
        time_ = 0.;
        observation_age_s_ = 0.;
        duration_ = scenario_.settings.duration_s;
        last_spent_time_ = -1.;
        all_spent_paused_ = false;
        timing_ = {};
        error_.clear();
        playback.paused = true;
        ++generation_;
        return true;
    } catch (const std::exception& e) {
        stop();
        error_ = e.what();
        playback.paused = true;
        return false;
    }
}
bool ViewerSession::load_scenario_file(const std::string& path, bool preview_only) {
    stop();
    try {
        auto doc = load_scenario_document(path);
        auto next = configure_run(scenario_from_json(doc), run_);
        auto indices = battery_indices(next);
        auto geometry = visual_geometry_from_json(doc, next);
        ThermalMesh mesh;
        VisualFrame frame;
        std::unique_ptr<Simulation> simulation;
        if (preview_only) {
            mesh = build_thermal_mesh(next);
            frame = initial_preview_frame(next, mesh);
        } else {
            simulation = std::make_unique<Simulation>(next);
            frame = capture_owned_visual_frame(*simulation);
            mesh = simulation->thermal_mesh();
        }
        source_path_ = path;
        document_ = std::move(doc);
        scenario_ = std::move(next);
        geometry_ = std::move(geometry);
        mesh_ = std::move(mesh);
        simulation_ = std::move(simulation);
        frame_ = std::move(frame);
        batteries_ = std::move(indices);
        replay_.reset();
        time_ = 0.;
        observation_age_s_ = 0.;
        duration_ = scenario_.settings.duration_s;
        last_spent_time_ = -1.;
        all_spent_paused_ = false;
        timing_ = {};
        error_.clear();
        playback.paused = true;
        ++generation_;
        return true;
    } catch (const std::exception& e) {
        stop();
        error_ = e.what();
        playback.paused = true;
        return false;
    }
}
void ViewerSession::apply_external_frame(const VisualFrame& frame) {
    playback.paused = true;
    frame_ = frame;
    time_ = frame.time_s;
}
void ViewerSession::restart() {
    resume_tracking();
    stop_recording();
    if (!has_session()) return;
    if (replay_)
        time_ = replay_->times().front();
    else {
        simulation_->reset();
        time_ = simulation_->time_s();
    }
    timing_ = {};
    playback.paused = true;
    all_spent_paused_ = false;
    error_.clear();
    refresh_frame();
}
void ViewerSession::seek(double seconds) {
    if (!replay_)
        return;
    time_ = std::clamp(seconds, replay_->times().front(), duration_);
    playback.paused = true;
    try { refresh_frame(); }
    catch (const std::exception& e) { error_ = e.what(); time_ = frame_.time_s; }
}
void ViewerSession::next_rupture() {
    if (!replay_)
        return;
    for (const auto& event : replay_->events())
        if (event.kind == "shell_rupture" && event.time_s > time_ + .01) {
            seek(replay_->event_observation_time(event.time_s));
            break;
        }
}
bool ViewerSession::kawasaki() const {
    return simulation_ && simulation_->colored_kawasaki();
}
bool ViewerSession::thermal_monte_carlo() const {
    return simulation_ && simulation_->thermal_monte_carlo();
}
PhysicsModules ViewerSession::physics_modules() const {
    return simulation_ ? simulation_->physics_modules() : scenario_.settings.modules;
}
void ViewerSession::set_physics_modules(const PhysicsModules& modules) {
    if (simulation_)
        simulation_->set_physics_modules(modules);
}
std::vector<ElectricalState> ViewerSession::electrical_states() const {
    return simulation_ ? simulation_->electrical_states() : std::vector<ElectricalState>{};
}
const std::vector<EventRecord>& ViewerSession::events() const {
    static const std::vector<EventRecord> empty;
    return replay_ ? replay_->events() : simulation_ ? simulation_->events() : empty;
}
std::string ViewerSession::source_label() const {
    return replay_ ? replay_->source_label() : scenario_.name;
}
} // namespace battery::ui
