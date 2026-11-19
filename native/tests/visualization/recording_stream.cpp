#include "battery_native/data/visual_recording.hpp"
#include "battery_native/scenario_document.hpp"
#include "battery_native/run_configuration.hpp"
#include "visual_frame_codec.hpp"
#include "recording_spatial.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <thread>
using namespace battery;
using Json=nlohmann::json;
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
void require(bool condition,const char* message) {if(!condition)throw std::runtime_error(message);}
Json index(const fs::path& dir) {std::ifstream f(dir/"manifest.json");return Json::parse(f);}
int main(int argc,char** argv) {try {
    const auto root=fs::temp_directory_path()/("battery-stream-"+std::to_string(Clock::now().time_since_epoch().count()));
    fs::create_directory(root);
    struct Cleanup {fs::path p;~Cleanup(){std::error_code ec;fs::remove_all(p,ec);}} cleanup{root};
    ThermalMesh mesh;mesh.object_offsets={0,64};
    VisualFrame f;f.cells.resize(1);f.charge_energy_j={42000};f.process.thermal_residual_j=1e-9;
    f.process.gas.resize(1);f.process.gas[0].temperature_k=734.123;f.process.gas[0].mass_kg=.123456789;
    f.process.channels.resize(1);f.process.channels[0].open=true;
    f.process.channels[0].transferred_kg=.23456789;f.process.channels[0].aperture_strips_m={.1,.2,.3,.4};
    const auto packed=pack_channels(f.process.channels);
    const auto unpacked=unpack_channels(packed);
    require(unpacked[0].aperture_strips_m[3]==float(.4)&&unpacked[0].open&&
        unpacked[0].transferred_kg==float(.23456789),"Compact channel field order changed");
    auto broken=packed;broken.get_binary().pop_back();
    bool invalid=false;try{unpack_channels(broken);}catch(const std::exception&){invalid=true;}
    require(invalid,"Truncated compact gas payload accepted");
    for(int z=0;z<4;++z)for(int y=0;y<4;++y)for(int x=0;x<4;++x) {
        ThermalVolume v;v.local_center_m={double(x),double(y),double(z)};v.size_m={1,1,1};mesh.volumes.push_back(v);
        f.samples.push_back({float(300+x+2*y+3*z),float(x)/3,0,0});
    }
    f.process.fracture_pixels={{0,3,0.},{0,19,.123456789012345},{0,47,1.}};
    auto pixels=unpack_fractures(pack_fractures(f.process.fracture_pixels));
    require(pixels.size()==2 && pixels[0].local==19 && pixels[1].local==47 &&
        pixels[0].opening_fraction==.123456789012345 && pixels[1].opening_fraction==1.,
        "Pixel locations/opening lost in sparse codec");
    auto bad_pixels=pack_fractures(f.process.fracture_pixels);bad_pixels.get_binary().pop_back();
    invalid=false;try{unpack_fractures(bad_pixels);}catch(const std::exception&){invalid=true;}
    require(invalid,"Truncated fracture payload accepted");
    // Old compact frames contain an empty array in this slot, not a binary mask.
    auto legacy=encode_frame(f,true);legacy["process"][2]=Json::array();
    require(decode_frame(legacy).process.fracture_pixels.empty(),"Legacy BATTVIEW4 compatibility lost");
    RecordingSpatial spatial(mesh);
    auto approximated=f;approximated.samples=spatial.reduce(f.samples);
    require(approximated.samples.size()==8,"Expected eight spatial keys");
    spatial.expand(approximated);
    require(approximated.samples[0][0]==303 && approximated.samples[63][0]==315,
        "Octant weighted reconstruction incorrect");
    {
        VisualRecorder recorder(root/"batch",Json::object(),"test",1,false,&mesh);
        recorder.append(f,{});recorder.flush();
        const auto bytes=fs::file_size(root/"batch/frames.cbor.z");
        const auto initial=index(root/"batch");require(initial.at("partial"),"Prefix not partial");
        f.time_s=.1;recorder.append(f,{}); // cold redundant frame omitted
        f.time_s=.2;f.cells[0].temperature_k=900;recorder.append(f,{{.19,"runaway_primary","B0"}});
        f.time_s=.3;f.cells[0].temperature_k=300;recorder.append(f,{{.19,"runaway_primary","B0"}});
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        require(fs::file_size(root/"batch/frames.cbor.z")==bytes && index(root/"batch")==initial,
            "Writer touched disk before the batch boundary");
        // Exercise the actual wall timer while physics is paused.
        std::this_thread::sleep_for(std::chrono::seconds(30));
        require(index(root/"batch").at("time_s").size()==3,"Timed batch not published");
        f.time_s=.4;recorder.append(f,{{.19,"runaway_primary","B0"}},true);recorder.finish();
        const auto j=index(root/"batch");require(!j.at("partial").get<bool>() && j.at("time_s").size()==4,
            "Final flush lost keyframe or failed to close");
        RecordedFrames reader(root/"batch/manifest.json",j);
        const auto peak=reader.sample(1);
        require(peak.time_s==.2 && peak.cells[0].temperature_k==900 && peak.charge_energy_j[0]==42000 &&
            peak.process.thermal_residual_j==1e-9,"Short peak / charge / ledger lost");
        require(std::abs(peak.process.gas[0].temperature_k-734.123)<=.126&&
            peak.process.gas[0].mass_kg==float(.123456789),"Compact gas quantization exceeded bound");
        require(peak.process.fracture_pixels.size()==2 && peak.process.fracture_pixels[0].local==19 &&
            peak.process.fracture_pixels[0].opening_fraction==.123456789012345,
            "Async compact recording lost Cartesian fracture pixels");
        require(j.at("events")[0].at("time_s")==.19,"Event timestamp shifted");
    }
    {
        VisualRecorder writer(root/"pixels",Json::object(),"pixels",1,false,&mesh);
        f.time_s=1.;writer.append(f,{});writer.flush();
        f.time_s=1.01;f.process.fracture_pixels.push_back({0,8,.00001});writer.append(f,{});
        f.time_s=1.02;f.process.fracture_pixels.back().opening_fraction=0.;writer.append(f,{});
        writer.finish();auto j=index(root/"pixels");
        require(j.at("time_s").size()==3,"New/closed pixel did not select a keyframe");
        RecordedFrames reader(root/"pixels/manifest.json",j);
        require(reader.sample(1).process.fracture_pixels.size()==3 &&
            reader.sample(0).process.fracture_pixels.size()==2 &&
            reader.sample(2).process.fracture_pixels.size()==2,"Random seek changed fracture topology");
        f.time_s=.4;
    }
    {
        VisualRecorder writer(root/"failure",Json::object(),"failure");writer.append(f,{});writer.flush();
        fs::rename(root/"failure",root/"saved-prefix");
        f.time_s+=1;writer.append(f,{});
        bool caught=false;try{writer.finish();}catch(const std::exception&){caught=true;}
        require(caught,"Background write failure was hidden");
        auto j=index(root/"saved-prefix");require(j.at("partial"),"Failed recording marked complete");
        RecordedFrames prefix(root/"saved-prefix/manifest.json",j);
        require(prefix.sample(0).time_s==.4,"Failed append corrupted committed prefix");
    }
    if(argc>=2) {
        VisualReplay replay(argv[1]);
        auto doc=load_scenario_document(replay.scenario_path());
        auto scenario=configure_run(scenario_from_json(doc),{replay.mesh_scale(),replay.isothermal()});
        auto real_mesh=build_thermal_mesh(scenario);
        auto frame=replay.sample(replay.times().back(),scenario,real_mesh);
        double old_ms=0;std::size_t old_bytes=0;
        for(int i=0;i<5;++i) {const auto start=Clock::now();auto packet=compress_frame(Json::to_cbor(encode_frame(frame)));
            old_ms+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();old_bytes=packet.size();}
        VisualRecorder writer(root/"bench",doc,"FSRI30 saved hot observation",replay.mesh_scale(),replay.isothermal(),&real_mesh);
        double enqueue_ms=0,max_ms=0;
        const auto batch_start=Clock::now();
        for(int i=0;i<10;++i) {frame.time_s+=.1;const auto start=Clock::now();writer.append(frame,replay.events(),true);
            const auto ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();enqueue_ms+=ms;max_ms=std::max(max_ms,ms);}
        writer.finish();
        const auto batch_ms=std::chrono::duration<double,std::milli>(Clock::now()-batch_start).count();
        auto j=index(root/"bench");
        Json report={{"old_encode_compress_mean_ms",old_ms/5},{"new_enqueue_mean_ms",enqueue_ms/10},{"new_enqueue_max_ms",max_ms},
            {"old_bytes_per_frame",old_bytes},{"new_bytes_per_frame",fs::file_size(root/"bench/frames.cbor.z")/10},
            {"new_encode_write_mean_ms",batch_ms/10},
            {"old_spatial_samples",frame.samples.size()},{"new_spatial_samples",RecordingSpatial(real_mesh).totals.size()},
            {"scope","Saved FSRI30 hot frame, forced unique timestamps; no solver, no temporal skipping in size ratio"}};
        std::cout<<report.dump(2)<<'\n';
        if(argc==3) {
            VisualRecorder preview(argv[2],doc,"FSRI30 saved hot observation / compact replay check",replay.mesh_scale(),replay.isothermal(),&real_mesh);
            const auto observation=replay.sample(replay.times().back(),scenario,real_mesh);
            preview.append(observation,replay.events(),true);preview.finish();
            VisualReplay compact((fs::path(argv[2])/"manifest.json").string());
            auto displayed=compact.sample(compact.times().front(),scenario,real_mesh);
            require(displayed.samples.size()==observation.samples.size() && displayed.charge_energy_j==observation.charge_energy_j &&
                displayed.process.thermal_residual_j==observation.process.thermal_residual_j,"Real compact replay lost fields/diagnostics");
        }
    }
    std::cout<<"Streaming recording: timed batching, spike/events, compact field, exact diagnostics, failure prefix PASS\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
