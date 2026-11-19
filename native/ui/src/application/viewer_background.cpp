#include "battery_ui/viewer_session.hpp"
#include <atomic>
#include <chrono>
#include <mutex>
#include <thread>

namespace battery::ui {
struct ViewerSession::Background {
    std::atomic<bool> stop{false};
    std::thread worker;
    mutable std::mutex mutex;
    BackgroundStatus status;
};

bool ViewerSession::suspend_tracking() {
    if (background_) return true;
    if (!simulation_ || replay_ || simulation_->finished()) return false;
    auto state = std::make_shared<Background>();
    state->status = {time_, duration_, timing_.steps, true, bool(recorder_),
                     recording_path_, error_, recording_error_};
    playback.paused = false;
    background_ = std::move(state);
    return true;
}

BackgroundStatus ViewerSession::background_status() const {
    if (!background_) return {};
    std::lock_guard lock(background_->mutex);
    return background_->status;
}

void ViewerSession::start_background() {
    if (!background_ || background_->worker.joinable()) return;
    auto state = background_;
    // This is the sole owner of mutable solver/session data until join().
    // The UI consumes only the small mutex-protected status above.
    state->worker = std::thread([this, state] {
        using Clock = std::chrono::steady_clock;
        auto previous = Clock::now();
        auto observed = previous;
        try {
            while (!state->stop.load() && !playback.paused && !simulation_->finished()) {
                const auto now = Clock::now();
                advance_live(std::chrono::duration<double>(now-previous).count(), 20);
                if (simulation_->finished()) playback.paused = true;
                previous = now;
                if (recorder_) {
                    try { recorder_->check(); }
                    catch (const std::exception& e) {
                        recording_error_ = e.what(); recorder_.reset();
                    }
                    // Same observation cadence as live mode, independent of
                    // rendering/vsync/minimization. Writer still chooses keys.
                    if (Clock::now()-observed >= std::chrono::milliseconds(100) || playback.paused) {
                        refresh_frame();
                        observed = Clock::now();
                    }
                }
                if (simulation_->finished()) finish_recording();
                std::lock_guard lock(state->mutex);
                state->status = {time_, duration_, timing_.steps, !playback.paused && !simulation_->finished(),
                                 bool(recorder_), recording_path_, error_, recording_error_};
            }
        } catch (const std::exception& e) {
            error_ = e.what(); playback.paused = true;
        }
        // Auto-pause retains the writer, just like tracked live mode. Finish
        // only at the end/error; resuming continues the same recording.
        if (!state->stop.load() && (simulation_->finished() || !error_.empty())) finish_recording();
        std::lock_guard lock(state->mutex);
        state->status = {time_, duration_, timing_.steps, false, bool(recorder_),
                         recording_path_, error_, recording_error_};
    });
}

void ViewerSession::resume_tracking() {
    if (!background_) return;
    background_->stop.store(true);
    if (background_->worker.joinable()) background_->worker.join();
    background_.reset();
    try { refresh_frame(); }
    catch (const std::exception& e) { error_ = e.what(); playback.paused = true; }
}
} // namespace battery::ui
