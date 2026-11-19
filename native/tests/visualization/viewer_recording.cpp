#include "battery_ui/viewer_session.hpp"
#include "battery_native/scenario_document.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <thread>
using namespace battery;
using namespace battery::ui;
using Json = nlohmann::json;
namespace fs = std::filesystem;
void require(bool value, const char* reason) { if (!value) throw std::runtime_error(reason); }
int main(int argc, char** argv) { try {
    require(argc == 2, "Expected scenario path");
    const auto root = fs::temp_directory_path() / ("battery-recording-test-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directory(root);
    struct Cleanup { fs::path p; ~Cleanup() { std::error_code ec; fs::remove_all(p, ec); } } cleanup{root};
    viewer::Options options; options.scenario_path = argv[1];
    ViewerSession session(options);
    auto doc = load_scenario_document(argv[1]);
    doc["name"] = "Unsaved experiment recording regression";
    require(session.start_snapshot(doc), session.error().c_str());
    Simulation reference(configure_run(scenario_from_json(doc), options.run));
    session.advance(.1, 0); reference.step(); // recording starts AFTER t=0
    require(session.start_recording((root/"capture").string()), session.recording_error().c_str());
    const auto begin = session.time();
    require(!session.open_recording((root/"absent").string()) && session.recording() &&
        !session.recorded() && session.time() == begin, "Bad open destroyed current experiment");
    std::vector<VisualFrame> frames{session.frame()};
    for (int i=0; i<5; ++i) {
        reference.step(); session.advance(.1, 0);
        auto expected = capture_owned_visual_frame(reference);
        require(session.time() == expected.time_s && session.frame().samples == expected.samples,
            "Recording changed CUDA trajectory");
        require(session.frame().process.thermal_residual_j == expected.process.thermal_residual_j,
            "Recording changed energy balance");
        frames.push_back(session.frame());
    }
    // Interrupted captures remain readable through the last committed manifest.
    for(int i=0;i<500 && !fs::exists(root/"capture/manifest.json");++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    VisualReplay partial((root/"capture/manifest.json").string());
    require(partial.source_label().find("PARTIAL") != std::string::npos, "Live archive is not marked partial");
    session.stop_recording();
    require(!session.recording(), "Recording did not stop");
    const auto live_time = session.time();
    require(!session.start_recording((root/"capture").string()) && session.time() == live_time,
        "Existing recording was overwritten");
    fs::rename(root/"capture", root/"moved");
    require(session.open_recording((root/"moved").string()), session.recording_error().c_str());
    require(session.recorded() && session.playback.paused && session.start_time() == begin,
        "Replay mode or nonzero start time lost");
    require(session.recording_path() == fs::absolute(root/"moved/manifest.json").string() &&
        !session.missing_recorded_fractures(), "Opened recording path or pixel fidelity lost");
    require(session.scenario().name == "Unsaved experiment recording regression", "Unsaved snapshot was not captured");
    std::ifstream recorded_index(root/"moved/manifest.json");
    const auto index=Json::parse(recorded_index);
    require(index.at("format")=="BATTVIEW5", "UI did not use compact keyframes");
    for (double time : index.at("time_s").get<std::vector<double>>()) {
        const auto found=std::find_if(frames.begin(),frames.end(),[&](const auto& f){return f.time_s==time;});
        require(found!=frames.end(), "Recording invented a keyframe time");
        const auto& expected=*found;
        session.seek(time);
        const auto& actual = session.frame();
        require(actual.time_s == expected.time_s && actual.samples.size() == expected.samples.size(),
            "Replay lost spatial field extent or physical time");
        for(std::size_t i=0;i<actual.samples.size();++i) {
            const auto object=session.mesh().volumes[i].object;
            float low=INFINITY,high=-INFINITY;
            for(int k=session.mesh().object_offsets[object];k<session.mesh().object_offsets[object+1];++k) {
                low=std::min(low,expected.samples[k][0]);high=std::max(high,expected.samples[k][0]);
            }
            require(actual.samples[i][0]>=low-.126f && actual.samples[i][0]<=high+.126f,
                "Spatial approximation invented a temperature outside the object range");
        }
        require(actual.charge_energy_j == expected.charge_energy_j,
            "Replay lost electrical charge reserve");
        require(actual.cells.front().chemical_energy_remaining_j == expected.cells.front().chemical_energy_remaining_j &&
            actual.process.thermal_residual_j == expected.process.thermal_residual_j &&
            actual.process.chemical_residual_j == expected.process.chemical_residual_j &&
            actual.process.mass_residual_kg == expected.process.mass_residual_kg &&
            actual.process.oxidizer_residual_kg == expected.process.oxidizer_residual_kg,
            "Replay lost chemical or balance diagnostics");
        require(actual.heaters.size() == expected.heaters.size() && actual.process.fracture_pixels.empty(),
            "Replay lost heater state or retained redundant fracture pixels");
        if (!actual.process.channels.empty())
            require(actual.process.channels.front().transferred_kg == float(expected.process.channels.front().transferred_kg),
                "Replay exceeded float32 channel approximation");
    }
    const auto key_times=index.at("time_s").get<std::vector<double>>();
    { auto replay_options=options; replay_options.replay_path=(root/"moved/manifest.json").string();
      ViewerSession opened(replay_options);
      require(opened.recording_path()==fs::absolute(replay_options.replay_path).string() &&
          !opened.missing_recorded_fractures(), "Command-line replay lost its file path or pixel fidelity"); }
    auto legacy_index=index; legacy_index["format"]="BATTVIEW4";
    { std::ofstream legacy(root/"moved/legacy.json"); legacy<<legacy_index; }
    require(session.open_recording((root/"moved/legacy.json").string()) && session.missing_recorded_fractures(),
        "Legacy recording incorrectly promises pixel fidelity");
    require(session.open_recording((root/"moved/manifest.json").string()) && !session.missing_recorded_fractures(),
        "Pixel fidelity flag leaked between recordings");
    require(key_times.size()>=2,"Final keyframe missing");
    session.seek((key_times[0]+key_times[1])/2);
    require(session.frame().time_s == key_times[0], "Archive invented an unrecorded physical state");
    session.restart(); session.playback.rate = 120; session.playback.paused = false; session.advance(.1);
    require(session.time() == session.duration() && session.playback.paused, "Replay failed to finish");
    require(session.start_live_from_recording() && !session.recorded() && !session.playback.paused &&
        session.time() == 0 && session.scenario().name == "Unsaved experiment recording regression",
        "Direct return to a fresh live experiment failed");
    require(session.start_recording((root/"single").string()), "Cannot record single frame");
    session.restart();
    require(!session.recording(), "Restart appended backwards into recording");
    require(session.open_recording((root/"single").string()) && session.time() == 0, "Single-frame archive not readable");
    session.playback.paused = false; session.advance(.1);
    require(session.playback.paused && std::isfinite(session.frame().time_s), "Single-frame playback invalid");
    require(session.start_snapshot(doc), "Cannot recover live session");
    const auto bytes = fs::file_size(root/"moved/frames.cbor.z");
    fs::resize_file(root/"moved/frames.cbor.z", bytes-1);
    require(!session.open_recording((root/"moved").string()) && session.has_session() && !session.recorded(),
        "Truncated archive replaced live session");
    // Sparse recordings stop on the first observation containing an event,
    // while retaining the event's actual physical timestamp in the timeline.
    const double event_time = (frames.front().time_s + frames.back().time_s) / 2;
    {
        VisualRecorder writer(root/"event", doc, "sparse event fixture", 1, false);
        writer.append(frames.front(), {});
        writer.append(frames.back(), {{event_time, "shell_rupture", "test-shell"}});
        writer.finish();
    }
    require(session.open_recording((root/"event").string()), "Cannot open sparse event fixture");
    session.next_rupture();
    require(session.time() == frames.back().time_s && session.events().front().time_s == event_time,
        "Next rupture shows a pre-event frame or rewrites event time");
    session.restart(); session.playback.auto_pause = AutoPause::EachRupture;
    session.playback.rate = 120; session.playback.paused = false; session.advance(.1);
    require(session.time() == frames.back().time_s && session.playback.paused,
        "Sparse replay missed event observation pause");
    // Closing the application finalizes the last accepted state.
    { ViewerSession closing(options);
      require(closing.start_recording((root/"closed").string()), "Cannot start closing test");
      closing.playback.paused = false; closing.advance(.01,0);
    }
    std::ifstream file(root/"closed/manifest.json"); const auto manifest = Json::parse(file);
    require(!manifest.at("partial").get<bool>() && manifest.at("time_s").size() == 2,
        "Application close lost the final observation");
    // No UI advance calls while detached: worker must progress and record,
    // then hand the very same physical state back for live viewing.
    {
        ViewerSession background(options);
        Simulation expected(configure_run(scenario_from_json(load_scenario_document(argv[1])), options.run));
        require(background.start_recording((root/"background").string()), "Cannot record background run");
        require(background.suspend_tracking(), "Cannot suspend live tracking");
        background.start_background();
        background.start_background(); // idempotent: never start a second solver
        std::this_thread::sleep_for(std::chrono::milliseconds(240));
        const auto status = background.background_status();
        require(status.time_s > 0 && status.steps > 0 && status.recording && status.error.empty(),
                "Detached solver/recording did not advance without the UI");
        background.resume_tracking();
        require(!background.tracking_suspended() && background.recording() &&
                background.frame().time_s == background.time(), "Resume lost writer or current observation");
        for (std::size_t i=0; i<background.timing().steps; ++i) expected.step();
        auto reference_frame = capture_owned_visual_frame(expected);
        require(background.time() == expected.time_s() && background.frame().samples == reference_frame.samples &&
                background.frame().process.thermal_residual_j == reference_frame.process.thermal_residual_j &&
                background.frame().process.mass_residual_kg == reference_frame.process.mass_residual_kg &&
                background.frame().process.chemical_residual_j == reference_frame.process.chemical_residual_j,
                "Background ownership changed CUDA trajectory or conservation ledgers");
        const auto first_resume = background.time();
        require(background.suspend_tracking(), "Cannot suspend tracking twice");
        background.start_background();
        std::this_thread::sleep_for(std::chrono::milliseconds(120));
        background.stop_recording(); // joins the worker before touching the writer
        require(!background.tracking_suspended() && background.time() > first_resume && !background.recording(),
                "Stop recording failed to join background calculation");
        VisualReplay recorded((root/"background/manifest.json").string());
        require(recorded.times().size() >= 3 && recorded.times().back() == background.time(),
                "Background recording lost intermediate/final frames");
        background.playback.paused = false; background.advance(.1, 0);
        require(background.time() > recorded.times().back(), "Resumed live solver stayed paused");
        require(background.open_recording((root/"background").string()) && !background.suspend_tracking(),
                "Replay was incorrectly sent to the live worker");
    }
    { ViewerSession closing(options);
      require(closing.start_recording((root/"background-close").string()) && closing.suspend_tracking(),
              "Cannot start background close test");
      closing.start_background();
      std::this_thread::sleep_for(std::chrono::milliseconds(80));
    }
    { std::ifstream closed(root/"background-close/manifest.json"); auto index=Json::parse(closed);
      require(!index.at("partial").get<bool>() && index.at("time_s").back().get<double>() > 0,
              "Closing background run lost recording finalization"); }
    { ViewerSession complete(options);
      auto short_doc=load_scenario_document(argv[1]); short_doc["simulation"]["duration_s"]=.2;
      require(complete.start_snapshot(short_doc) && complete.duration()==.2, "Cannot create short end-of-run fixture");
      require(complete.start_recording((root/"background-end").string()) && complete.suspend_tracking(),
              "Cannot start background completion test");
      complete.start_background();
      for(int i=0;i<500 && complete.background_status().running;++i)
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
      auto status=complete.background_status();
      require(!status.running && !status.recording && status.error.empty() && status.time_s>=.2-1e-10,
              "Background end did not finish and close recording");
      complete.resume_tracking();
      require(complete.playback.paused && complete.frame().time_s==complete.time(), "Completed resume is stale");
    }
    std::cout << "Recording: identical CUDA trajectory; portable unsaved snapshot; spatial fields and ledgers; "
        "partial/single frames; seek/restart/close; invalid-file recovery PASS\n";
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; } }
