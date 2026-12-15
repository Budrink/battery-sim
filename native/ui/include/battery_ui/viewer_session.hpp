#pragma once
#include "battery_ui/options.hpp"
#include "battery_native/data/visual_frame.hpp"
#include <memory>
#include "battery_native/data/visual_recording.hpp"

namespace battery::ui {
enum class AutoPause { Never, EachRupture, EachSpentCell, AllSpent };
enum class ComputePriority { Balanced, Fast, MaxSpeed };
struct PlaybackControls {
    bool paused = true;
    float rate = 5;
    AutoPause auto_pause = AutoPause::Never;
    ComputePriority compute_priority = ComputePriority::Balanced;
};
struct SessionTiming {
    double solver_ms = 0, simulated_s = 0, solver_s = 0, wall_s = 0;
    std::size_t steps = 0;
    bool running = false;
};
struct BackgroundStatus {
    double time_s = 0, duration_s = 0;
    std::size_t steps = 0;
    bool running = false, recording = false;
    std::string recording_path, error, recording_error;
};

// Application service (roughly a C# application-session class). Owns the live
// solver OR recording, never a window. Views issue commands and read snapshots;
// they cannot call Simulation::step or mutate the computational scenario.
class ViewerSession {
  public:
    explicit ViewerSession(const viewer::Options&);
    ~ViewerSession();
    // Request on the UI thread; start at the next application-loop boundary.
    // While suspended, UI must use only background_status/resume_tracking.
    bool suspend_tracking();
    void start_background();
    void resume_tracking();
    bool tracking_suspended() const { return bool(background_); }
    BackgroundStatus background_status() const;
    bool start_recording(const std::string& directory);
    void stop_recording();
    bool open_recording(const std::string& manifest);
    bool start_live_from_recording(); // saved scenario, fresh physical state at t=0
    bool recording() const { return bool(recorder_); }
    const std::string& recording_path() const { return recording_path_; }
    const std::string& recording_error() const { return recording_error_; }
    double start_time() const { return replay_ ? replay_->times().front() : 0.; }
    void advance(double elapsed_wall_s, double wall_budget_ms = -1);
    bool start_snapshot(const nlohmann::json&); // stop old solver before validating/allocating new one
    bool load_preview_document(const nlohmann::json&); // stop old solver and restore clean CPU preview state
    bool load_scenario_file(const std::string& path, bool preview_only = false);
    void apply_external_frame(const VisualFrame& frame);
    const nlohmann::json& document() const { return document_; }
    void stop(); // release CUDA state; retain only the last CPU display snapshot
    void pause_for_editor();
    bool has_session() const { return bool(simulation_) || bool(replay_); }
    void restart();
    void seek(double seconds); // recordings only
    void next_rupture();
    bool kawasaki() const;
    bool thermal_monte_carlo() const;
    PhysicsModules physics_modules() const;
    void set_physics_modules(const PhysicsModules&);
    std::vector<ElectricalState> electrical_states() const;

    PlaybackControls playback;
    const Scenario& scenario() const {
        return scenario_;
    }
    const ThermalMesh& mesh() const {
        return mesh_;
    }
    const VisualGeometry& geometry() const {
        return geometry_;
    }
    const VisualFrame& frame() const {
        return frame_;
    }
    const std::vector<int>& batteries() const {
        return batteries_;
    }
    const std::vector<EventRecord>& events() const;
    const SessionTiming& timing() const {
        return timing_;
    }
    const std::string& error() const {
        return error_;
    }
    const std::string& source_path() const {
        return source_path_;
    }
    std::string source_label() const;
    bool recorded() const {
        return bool(replay_);
    }
    bool approximate_recording() const { return replay_ && replay_->approximate(); }
    bool missing_recorded_fractures() const { return replay_ && !replay_->fracture_pixels_available(); }
    double time() const {
        return time_;
    }
    double duration() const {
        return duration_;
    }
    std::size_t generation() const {
        return generation_;
    }

  private:
    void refresh_frame();
    void record_frame();
    void finish_recording();
    void update_last_spent_time();
    void advance_live(double elapsed_wall_s, double wall_budget_ms);
    void advance_replay(double elapsed_wall_s);
    RunConfiguration run_;
    nlohmann::json document_;
    std::unique_ptr<VisualRecorder> recorder_;
    std::string recording_path_, recording_error_;
    Scenario scenario_;
    ThermalMesh mesh_;
    VisualGeometry geometry_;
    VisualFrame frame_;
    std::unique_ptr<Simulation> simulation_;
    std::unique_ptr<VisualReplay> replay_;
    std::vector<int> batteries_;
    SessionTiming timing_;
    std::string source_path_, error_;
    double time_ = 0, duration_ = 0, last_spent_time_ = -1;
    double observation_age_s_ = 0;
    bool all_spent_paused_ = false;
    std::size_t generation_ = 0;
    struct Background;
    std::shared_ptr<Background> background_;
};
} // namespace battery::ui
