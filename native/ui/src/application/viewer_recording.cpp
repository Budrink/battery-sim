#include "battery_ui/viewer_session.hpp"
#include "battery_native/scenario_document.hpp"
#include <filesystem>
namespace battery::ui {
bool ViewerSession::start_recording(const std::string& directory) {
    resume_tracking();
    if (recorder_ || !simulation_) {
        recording_error_ = "Start a live experiment before recording";
        return false;
    }
    try {
        refresh_frame();
        auto next = std::make_unique<VisualRecorder>(directory, document_,
            std::filesystem::path(source_path_).filename().string() + " / " + scenario_.name,
                                                    run_.environment_mesh_scale, run_.isothermal_batteries, &mesh_);
        next->append(frame_, events());
        recording_path_ = next->manifest_path();
        recorder_ = std::move(next);
        recording_error_.clear();
        return true;
    } catch (const std::exception& e) { recording_error_ = e.what(); return false; }
}
void ViewerSession::record_frame() {
    if (!recorder_) return;
    try { recorder_->append(frame_, events()); }
    catch (const std::exception& e) {
        // A failed disk write must not abort or change the physical experiment.
        // The last atomically published prefix remains marked partial.
        recording_error_ = e.what();
        recorder_.reset();
    }
}
void ViewerSession::stop_recording() {
    resume_tracking();
    finish_recording();
}
void ViewerSession::finish_recording() {
    if (!recorder_) return;
    try {
        if (frame_.time_s != time_) refresh_frame();
        if (recorder_) {
            recorder_->append(frame_, events(), true);
            recorder_->finish();
        }
    } catch (const std::exception& e) { recording_error_ = e.what(); }
    recorder_.reset();
}
bool ViewerSession::start_live_from_recording() {
    if (!replay_) return false;
    // Copy before replacement. A visual archive cannot restore solver state.
    const auto document = document_;
    recording_error_.clear();
    const bool started = start_snapshot(document);
    if (!started) recording_error_ = error_;
    return started;
}
bool ViewerSession::open_recording(const std::string& path) {
    resume_tracking();
    try {
        auto manifest = std::filesystem::path(path);
        if (std::filesystem::is_directory(manifest)) manifest /= "manifest.json";
        auto replay = std::make_unique<VisualReplay>(manifest.string());
        auto document = load_scenario_document(replay->scenario_path());
        RunConfiguration configuration{replay->mesh_scale(), replay->isothermal()};
        auto scenario = configure_run(scenario_from_json(document), configuration);
        std::vector<int> batteries;
        for (std::size_t i = 0; i < scenario.cells.size(); ++i)
            if (scenario.cells[i].is_battery) batteries.push_back(int(i));
        if (batteries.empty()) throw std::runtime_error("Recording has no batteries");
        auto mesh = build_thermal_mesh(scenario);
        auto geometry = visual_geometry_from_json(document, scenario);
        auto frame = replay->sample(replay->times().front(), scenario, mesh);
        // Validate before releasing a live solver: a bad file leaves it intact.
        stop();
        source_path_ = replay->scenario_path();
        recording_path_ = std::filesystem::absolute(manifest).string();
        document_ = std::move(document); run_ = configuration;
        scenario_ = std::move(scenario); mesh_ = std::move(mesh); geometry_ = std::move(geometry);
        frame_ = std::move(frame); batteries_ = std::move(batteries); replay_ = std::move(replay);
        time_ = replay_->times().front(); duration_ = replay_->times().back();
        timing_ = {}; observation_age_s_ = 0; all_spent_paused_ = false;
        update_last_spent_time();
        error_.clear(); recording_error_.clear(); ++generation_;
        return true;
    } catch (const std::exception& e) { recording_error_ = e.what(); return false; }
}
} // namespace battery::ui
