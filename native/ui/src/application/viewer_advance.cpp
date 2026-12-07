#include "battery_ui/viewer_session.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
namespace battery::ui {
namespace {
using Clock = std::chrono::steady_clock;
bool stops_at(AutoPause mode, const EventRecord& event) {
    return (mode == AutoPause::EachRupture && event.kind == "shell_rupture") ||
           (mode == AutoPause::EachSpentCell && event.kind == "runaway_complete");
}
}
void ViewerSession::advance(double elapsed_wall_s, double wall_budget_ms) {
    if (tracking_suspended()) return; // worker owns the live state exclusively
    if (recorder_) try { recorder_->check(); }
    catch (const std::exception& e) { recording_error_=e.what();recorder_.reset(); }
    if (!has_session()) {
        playback.paused = true;
        timing_.running = false;
        return;
    }
    if (playback.paused) {
        if (frame_.time_s != time_) {
            try { refresh_frame(); }
            catch (const std::exception& e) { error_ = e.what(); time_ = frame_.time_s; }
        }
        timing_.running = false;
        return;
    }
    if (replay_) {
        try { advance_replay(elapsed_wall_s); }
        catch (const std::exception& e) { error_ = e.what(); playback.paused = true; time_ = frame_.time_s; }
    }
    else
        advance_live(elapsed_wall_s, wall_budget_ms);
    observation_age_s_ += std::max(0., elapsed_wall_s);
    // At most 10 live observations/s; all accepted physical steps and event
    // detection still run. Pause/end/seek always publish the final state.
    if (frame_.time_s != time_ && (replay_ || playback.paused || observation_age_s_ >= .1))
        try { refresh_frame(); }
        catch (const std::exception& e) { error_ = e.what(); playback.paused = true; time_ = frame_.time_s; }
    if (simulation_ ? simulation_->finished() : time_ >= duration_) stop_recording();
}
void ViewerSession::advance_replay(double elapsed_wall_s) {
    const double before = time_;
    time_ = std::min(duration_, time_ + std::min(.1, elapsed_wall_s) * playback.rate);
    for (const auto& event : replay_->events()) {
        const double observation = replay_->event_observation_time(event.time_s);
        if (stops_at(playback.auto_pause, event) && observation > before + 1e-8 && observation <= time_) {
            time_ = observation;
            playback.paused = true;
            break;
        }
    }
    const double last_spent = last_spent_time_ < 0 ? -1 : replay_->event_observation_time(last_spent_time_);
    if (playback.auto_pause == AutoPause::AllSpent && last_spent > before + 1e-8 && last_spent <= time_) {
        time_ = last_spent;
        playback.paused = true;
    }
    if (time_ >= duration_)
        playback.paused = true;
}
void ViewerSession::advance_live(double elapsed_wall_s, double wall_budget_ms) {
    const double budget_ms =
        wall_budget_ms >= 0. ? wall_budget_ms
        : playback.compute_priority == ComputePriority::MaxSpeed ? 80.
        : playback.compute_priority == ComputePriority::Fast     ? 32.
                                                                 : 12.;
    const auto begin = Clock::now();
    const auto steps = simulation_->step_count();
    const auto event_count = simulation_->events().size();
    const double before = time_;
    try {
        // Budget the UI batch, never change or interpolate physical steps.
        do {
            // Exact per-event pause keeps the single-step diagnostic path.
            // Normal playback publishes a small GPU batch, not every substep.
            const double ms_per_step = timing_.steps ? 1000.*timing_.solver_s/timing_.steps : budget_ms;
            const unsigned batch_steps = static_cast<unsigned>(std::clamp(
                budget_ms/std::max(.1, ms_per_step), 1., 32.));
            const bool progressed = playback.auto_pause == AutoPause::Never
                ? simulation_->advance_batch(batch_steps) : simulation_->step();
            if (!progressed) {
                playback.paused = true;
                break;
            }
            if (playback.auto_pause == AutoPause::EachRupture ||
                playback.auto_pause == AutoPause::EachSpentCell)
                for (std::size_t k = event_count; k < simulation_->events().size(); ++k)
                    if (stops_at(playback.auto_pause, simulation_->events()[k]))
                        playback.paused = true;
            if (playback.auto_pause == AutoPause::AllSpent && !all_spent_paused_ &&
                simulation_->all_batteries_destroyed()) {
                playback.paused = true;
                all_spent_paused_ = true;
            }
        } while (!playback.paused &&
                 std::chrono::duration<double, std::milli>(Clock::now() - begin).count() < budget_ms);
    } catch (const std::exception& e) {
        error_ = e.what();
        playback.paused = true;
        std::fprintf(stderr, "Solver paused at t=%.9f s, step=%zu: %s\n",
                     simulation_->time_s(), simulation_->step_count(), error_.c_str());
    }
    time_ = simulation_->time_s();
    timing_.solver_ms = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    timing_.simulated_s += time_ - before;
    timing_.solver_s += timing_.solver_ms / 1000;
    timing_.wall_s += timing_.running ? elapsed_wall_s : timing_.solver_ms / 1000;
    timing_.steps += simulation_->step_count() - steps;
    timing_.running = !playback.paused;
}
} // namespace battery::ui
