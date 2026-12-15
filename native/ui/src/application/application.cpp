#include "battery_ui/application.hpp"
#include "battery_ui/options.hpp"
#include "battery_ui/viewer_session.hpp"
#include "battery_ui/experiment_editor.hpp"
#include "platform/desktop_host.hpp"
#include "viewer/viewer_window.hpp"
#include "editor/views/editor_desktop.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <array>
#include <thread>
namespace battery::ui {
int run(int argc, char** argv) {
    try {
        const auto options = viewer::parse_options(argc, argv);
        ViewerSession session(options);
        DesktopHost host(options.hidden);
        EditorDesktop editor_desktop(host, options.hidden);
        auto& editor = editor_desktop.editor();
        editor.try_load(session.source_path());
        editor.open = options.editor;
        ViewerWindow view(session, editor, options.hidden, options.lifecycle, !options.paused);
        using Clock = std::chrono::steady_clock;
        auto tick = Clock::now();
        const auto started = tick;
        auto capture = options.screenshot_path;
        int frames = 0, viewer_frames = 0;
        const bool profile = std::getenv("BATTERY_UI_PROFILE") != nullptr;
        std::array<double, 5> costs{};
        double solver_cost=0;
        bool previously_paused = session.playback.paused;
        while (!host.should_close()) {
            host.poll_events();
            if (session.tracking_suspended()) {
                // Do not read live session fields here: the worker owns them.
                // Starting at a loop boundary avoids races with the click frame.
                session.start_background();
                const auto now = Clock::now();
                host.begin_frame();
                view.draw_background();
                ++frames;
                const bool capture_now = !capture.empty() && (!options.frame_limit || frames >= options.frame_limit);
                host.present(capture_now ? capture : std::string{}, false, true);
                if (capture_now) capture.clear();
                if (options.frame_limit && frames >= options.frame_limit) break;
                std::this_thread::sleep_until(now + std::chrono::milliseconds(100));
                tick = Clock::now();
                continue;
            }
            if (editor.take_stop_request()) session.stop();
            if (auto snapshot = editor.take_run()) {
                if (session.start_snapshot(*snapshot)) {
                    view.new_snapshot();
                    editor.open = false;
                    host.focus();
                } else editor.report_run_error(session.error());
            }
            const auto now = Clock::now();
            const double elapsed = std::chrono::duration<double>(now - tick).count();
            tick = now;
            const auto solver_before=session.timing().solver_s;
            const bool editing = editor.open;
            if (editing) session.pause_for_editor();
            else session.advance(elapsed);
            solver_cost += (session.timing().solver_s-solver_before)*1000.;
            const auto advanced = Clock::now();
            // Startup with --editor still needs one visible frozen main frame.
            const bool draw_viewer = !editing || !host.has_frozen_frame();
            if (draw_viewer) host.begin_frame();
            const auto begun = Clock::now();
            if (draw_viewer) {
                view.draw(std::min(.1, elapsed));
                ++viewer_frames;
            }
            const auto drawn = Clock::now();
            ++frames;
            const bool capture_now =
                !capture.empty() && (!options.frame_limit || frames >= options.frame_limit);
            if (draw_viewer) host.present(capture_now ? capture : std::string{}, editor.open || session.tracking_suspended());
            else host.present_frozen(capture_now ? capture : std::string{});
            const auto presented = Clock::now();
            if (editor.open) session.pause_for_editor();
            editor_desktop.draw(capture_now && editor.open ? capture + ".editor.ppm" : std::string{});
            if (editing) host.discard_input();
            if (session.playback.paused != previously_paused) {
                std::fprintf(stderr,
                    "Playback %s: t=%.9f / %.9f s; editor=%d; auto_pause=%d; error=%s\n",
                    session.playback.paused ? "paused" : "running", session.time(),
                    session.duration(), int(editor.open), int(session.playback.auto_pause),
                    session.error().empty() ? "none" : session.error().c_str());
                previously_paused = session.playback.paused;
            }
            // Editor has no vsync (normally the viewer supplies it). With the
            // viewer completely suspended, pace only this lightweight window.
            if (editing) std::this_thread::sleep_until(now + std::chrono::microseconds(16667));
            if (profile) {
                const std::array stamps{now, advanced, begun, drawn, presented, Clock::now()};
                for (std::size_t i=0; i<costs.size(); ++i)
                    costs[i] += std::chrono::duration<double, std::milli>(stamps[i+1]-stamps[i]).count();
                if (frames % 60 == 0) {
                    std::fprintf(stderr, "UI ms/frame: advance=%.3f (solver=%.3f) begin=%.3f draw=%.3f present=%.3f editor=%.3f t=%.3f\n",
                        costs[0]/60, solver_cost/60, costs[1]/60, costs[2]/60, costs[3]/60, costs[4]/60, session.time());
                    costs.fill(0);
                    solver_cost=0;
                }
            }
            if (capture_now)
                capture.clear();
            if (options.frame_limit && frames >= options.frame_limit)
                break;
        }
        session.resume_tracking();
        std::printf("Viewer: %d frames in %.3f s (includes vsync); mode=%s; t=%.3f\n", frames,
                    std::chrono::duration<double>(Clock::now() - started).count(),
                    session.recorded() ? "recorded" : "live", session.time());
        std::printf("Simulation window rendered frames: %d\n", viewer_frames);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "battery viewer: %s\n", e.what());
        return 1;
    }
}
} // namespace battery::ui
