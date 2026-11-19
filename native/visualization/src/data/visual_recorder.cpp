#include "battery_native/data/visual_recording.hpp"
#include "visual_frame_codec.hpp"
#include "recording_spatial.hpp"
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <mutex>
#include <thread>

namespace battery {
using Json=nlohmann::json;
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
struct VisualRecorder::Impl {
    struct Item { VisualFrame frame; std::vector<EventRecord> events; std::size_t bytes; };
    static constexpr std::size_t queue_limit=64*1024*1024, batch_limit=32*1024*1024;
    fs::path directory;
    Json manifest;
    std::unique_ptr<RecordingSpatial> spatial;
    std::ofstream stream;
    std::thread worker;
    mutable std::mutex mutex;
    std::condition_variable ready, drained;
    std::deque<Item> queue;
    std::size_t queued_bytes=0, submitted=0, processed=0, published=0, flush_target=0;
    bool finishing=false, finished=false, flush_requested=false;
    std::exception_ptr failure;
    // Selection state is caller-owned; the worker never reads this state.
    double last_time=-1, observed_time=-1;
    std::vector<CellState> last_cells;
    std::vector<double> last_charge;
    std::size_t last_events=0;
    std::vector<FracturePixelObservation> last_pixels;
    double last_gas_max=0;
    Clock::time_point last_selected=Clock::now();
    void publish(bool complete) {
        stream.flush();
        manifest["partial"]=!complete;
        std::ofstream file(directory/"manifest.json.tmp");
        file<<manifest.dump()<<'\n';file.close();
        if(!file)throw std::runtime_error("Cannot publish recording manifest");
        fs::rename(directory/"manifest.json.tmp",directory/"manifest.json");
    }
    void run() noexcept {
        try {
            std::vector<std::uint8_t> batch;
            auto deadline=Clock::now()+std::chrono::seconds(30);
            std::uint64_t offset=0;
            for(;;) {
                Item item;
                bool have=false, close=false, flush=false;
                {
                    std::unique_lock lock(mutex);
                    ready.wait_until(lock,deadline,[&]{return !queue.empty()||finishing||flush_requested;});
                    if(!queue.empty()) {item=std::move(queue.front());queue.pop_front();queued_bytes-=item.bytes;have=true;}
                    close=finishing&&!have;
                    flush=flush_requested&&!have;
                }
                if(have) {
                    const auto packet=compress_frame(Json::to_cbor(encode_frame(item.frame, bool(spatial))),
                                                     spatial ? Z_DEFAULT_COMPRESSION : Z_BEST_SPEED);
                    batch.insert(batch.end(),packet.begin(),packet.end());
                    offset+=packet.size();
                    manifest["time_s"].push_back(item.frame.time_s);
                    manifest["offsets"].push_back(offset);
                    auto& events=manifest["events"];events=Json::array();
                    for(const auto& e:item.events)if(e.time_s<=item.frame.time_s)
                        events.push_back({{"time_s",e.time_s},{"kind",e.kind},{"id",e.entity_id}});
                    ++processed;
                }
                // One initial frame gives a recoverable prefix. Afterwards the
                // disk sees only 30-wall-second / bounded-memory batches.
                if(close||flush||processed==1||Clock::now()>=deadline||batch.size()>=batch_limit) {
                    if(!batch.empty())stream.write(reinterpret_cast<const char*>(batch.data()),batch.size());
                    if(!batch.empty()||close)publish(close);
                    batch.clear();deadline=Clock::now()+std::chrono::seconds(30);
                    {
                        std::lock_guard lock(mutex);published=processed;
                        if(published>=flush_target)flush_requested=false;
                        if(close)finished=true;
                    }
                    drained.notify_all();
                }
                if(close) {stream.close();return;}
            }
        } catch(...) {
            std::lock_guard lock(mutex);failure=std::current_exception();finished=true;
            queue.clear();queued_bytes=0;drained.notify_all();
        }
    }
};
VisualRecorder::VisualRecorder(const fs::path& directory,const Json& document,const std::string& label,
                               int mesh_scale,bool isothermal,const ThermalMesh* mesh)
    :directory_(fs::absolute(directory)),impl_(std::make_unique<Impl>()) {
    auto& p=*impl_;p.directory=directory_;
    if(mesh)p.spatial=std::make_unique<RecordingSpatial>(*mesh);
    fs::create_directories(directory_.parent_path());
    if(!fs::create_directory(directory_))throw std::runtime_error("Recording directory already exists");
    std::ofstream scenario(directory_/"scenario.json");scenario<<document.dump(2)<<'\n';scenario.close();
    if(!scenario)throw std::runtime_error("Cannot save recording scenario");
    p.stream.exceptions(std::ios::badbit|std::ios::failbit);
    p.stream.open(directory_/"frames.cbor.z",std::ios::binary);
    p.manifest={{"format",mesh?"BATTVIEW5":"BATTVIEW3"},{"frame_codec","cbor-zlib"},
        {"field_layouts",recording_field_layouts()},{"scenario_path","scenario.json"},{"source_label",label},
        {"time_s",Json::array()},{"offsets",{0}},{"events",Json::array()},{"partial",true},
        {"mesh_scale",mesh_scale},{"isothermal_batteries",isothermal},{"solver_checkpoint",false},
        {"flush_wall_s",30},{"batch_limit_bytes",Impl::batch_limit},{"queue_limit_bytes",Impl::queue_limit},
        {"sampling",mesh?"Adaptive owned keyframes: 2 K object change, events, charge, or 2 physical seconds; held on seek":"Owned observations; held on seek"}};
    if(mesh)p.manifest["approximation"]={{"spatial","object-octants-v1"},{"temperature_quantum_K",.25},
        {"gas_codec","gas18-channel23-f32le-column-v1"},{"gas_temperature_quantum_K",.25},
        {"fraction_quantum",1./255.},{"fractures","sparse-i32-i32-f64-column-v1"},
        {"diagnostics","object temperatures, charge, events and conservation ledgers unchanged at keyframes"}};
    for(const char* key:{"BATTERY_FORCED_VENTILATION_CONFIG","BATTERY_GAS_REGION_MECHANICAL_ONLY","BATTERY_GAS_REGION_FINITE_STAGES",
        "BATTERY_GAS_REGION_MIXING","BATTERY_GAS_REGION_ACCESS","BATTERY_GAS_REGION_SIZE",
        "BATTERY_GAS_REGION_ADAPTIVE","BATTERY_GAS_FREE_METHOD","BATTERY_GAS_FREE_SWEEPS",
        "BATTERY_GAS_FREE_EXPOSURE_S","BATTERY_GAS_FREE_QUIET","BATTERY_GAS_CUDA_BLOCKS","BATTERY_GAS_CUDA_THREADS"})
        if(const char* value=std::getenv(key))p.manifest["runtime_environment"][key]=value;
    p.worker=std::thread([&p]{p.run();});
}
VisualRecorder::~VisualRecorder() {try{finish();}catch(...){} }
void VisualRecorder::check() const {
    std::lock_guard lock(impl_->mutex);
    if(impl_->failure)std::rethrow_exception(impl_->failure);
}
void VisualRecorder::append(const VisualFrame& f,const std::vector<EventRecord>& events,bool force) {
    auto& p=*impl_;check();
    if(p.finishing)throw std::logic_error("Recording already finished");
    if(f.device_samples)throw std::runtime_error("Recording requires owned samples");
    if(!std::isfinite(f.time_s)||f.time_s<p.observed_time)throw std::runtime_error("Recording time went backwards");
    p.observed_time=f.time_s;
    if(f.time_s==p.last_time)return;
    double gas_max=0.;for(const auto& g:f.process.gas)gas_max=std::max(gas_max,g.temperature_k);
    bool keep=force||!p.spatial||p.last_time<0||f.time_s-p.last_time>=2.||events.size()!=p.last_events||
        f.cells.size()!=p.last_cells.size()||std::abs(gas_max-p.last_gas_max)>=10.||
        Clock::now()-p.last_selected>=std::chrono::seconds(1);
    if(!keep)for(std::size_t i=0;i<f.cells.size();++i) {
        const auto& a=f.cells[i];const auto& b=p.last_cells[i];
        if(a.mode!=b.mode||std::abs(a.temperature_k-b.temperature_k)>=2.||
           std::abs(a.max_temperature_k-b.max_temperature_k)>=2.||std::abs(a.damage-b.damage)>=.01||
           (i<f.charge_energy_j.size()&&i<p.last_charge.size()&&
            std::abs(f.charge_energy_j[i]-p.last_charge[i])>std::max(1.,.005*p.last_charge[i]))) {keep=true;break;}
    }
    if(!keep) {
        std::size_t previous=0;
        for(const auto& pixel:f.process.fracture_pixels)if(pixel.opening_fraction>0) {
            if(previous>=p.last_pixels.size()) {keep=true;break;}
            const auto& old=p.last_pixels[previous++];
            if(pixel.object!=old.object || pixel.local!=old.local ||
               std::abs(pixel.opening_fraction-old.opening_fraction)>=.01) {keep=true;break;}
        }
        keep=keep || previous!=p.last_pixels.size();
    }
    if(!keep)return;
    // Keep diagnostic arrays and a sparse fracture map. Reduce the dense
    // thermal field directly, without first duplicating the full VisualFrame.
    VisualFrame owned;
    owned.time_s=f.time_s;owned.temperature_window_s=f.temperature_window_s;
    owned.temperature_coverage_s=f.temperature_coverage_s;owned.cells=f.cells;
    owned.interfaces=f.interfaces;owned.process=f.process;
    owned.heaters=f.heaters;owned.charge_energy_j=f.charge_energy_j;owned.known_channels=f.known_channels;
    if(p.spatial) {owned.samples=p.spatial->reduce(f.samples);std::erase_if(owned.process.fracture_pixels,[](const auto& p){return p.opening_fraction==0.;});}
    else owned.samples=f.samples;
    const auto bytes=owned.samples.size()*sizeof(owned.samples[0])+owned.cells.size()*sizeof(CellState)+
        owned.interfaces.size()*sizeof(InterfaceState)+owned.process.gas.size()*sizeof(GasState)+
        owned.process.channels.size()*sizeof(GasChannelState)+owned.process.fracture_pixels.size()*sizeof(FracturePixelObservation)+
        events.size()*sizeof(EventRecord)+owned.heaters.size()*sizeof(HeatingProtocolState)+owned.charge_energy_j.size()*sizeof(double);
    {
        std::lock_guard lock(p.mutex);
        if(p.failure)std::rethrow_exception(p.failure);
        if(bytes+p.queued_bytes>Impl::queue_limit)
            throw std::runtime_error("Recording writer fell behind (64 MiB queue); saved prefix retained");
        p.queue.push_back({std::move(owned),events,bytes});p.queued_bytes+=bytes;++p.submitted;
    }
    p.last_pixels.clear();
    for(const auto& pixel:f.process.fracture_pixels)if(pixel.opening_fraction>0)p.last_pixels.push_back(pixel);
    p.last_time=f.time_s;p.last_cells=f.cells;p.last_charge=f.charge_energy_j;
    p.last_events=events.size();p.last_gas_max=gas_max;p.last_selected=Clock::now();p.ready.notify_one();
}
void VisualRecorder::flush() {
    auto& p=*impl_;std::unique_lock lock(p.mutex);
    const auto target=p.submitted;p.flush_target=target;p.flush_requested=true;p.ready.notify_one();
    p.drained.wait(lock,[&]{return p.published>=target||p.failure;});
    if(p.failure)std::rethrow_exception(p.failure);
}
void VisualRecorder::finish() {
    if(!impl_)return;
    auto& p=*impl_;
    {std::lock_guard lock(p.mutex);p.finishing=true;}
    p.ready.notify_one();if(p.worker.joinable())p.worker.join();check();
}
} // namespace battery
