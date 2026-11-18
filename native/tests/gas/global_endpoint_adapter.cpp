#include "battery_native/gas/transport/gas_direction_memory.hpp"
#include "battery_native/gas/transport/kinetic_connectivity.hpp"
#include "battery_native/gas/transport/cuda_gas_transport.hpp"
#include "battery_native/gas/transport/kawasaki_gas.hpp"
#include "battery_native/gas/transport/kawasaki_gas_math.hpp"
#include "battery_native/scenario_io.hpp"
#include "battery_native/simulation/simulation.hpp"
#include "battery_native/io/checkpoint_io.hpp"
#include <cuda_runtime.h>
#include <cstdlib>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace battery;
namespace gd = battery::gas_direction;
void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
void checked(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}
template <class T> struct Buffer {
    T* p = nullptr;
    std::size_t n;
    explicit Buffer(std::size_t count) : n(count) {
        if (n)
            checked(cudaMalloc(&p, n * sizeof(T)));
    }
    ~Buffer() {
        if (p)
            cudaFree(p);
    }
    void put(const std::vector<T>& v) {
        require(v.size() == n, "buffer size");
        if (n)
            checked(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> get() const {
        std::vector<T> v(n);
        if (n)
            checked(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};
Scenario branch(bool inertia) {
    Scenario s;
    s.gas_model.cuda_network_transport = true;
    s.gas_model.averaged_network_transport = true;
    s.gas_model.directional_inertia = inertia;
    s.gas_model.dynamic_viscosity_pa_s = 2e-5;
    s.gas_model.coupled_transport_interval_s = .001;
    s.gas_model.averaged_payload_iterations = 64;
    s.settings.minimum_dt_s = 0.;
    s.gas_compartments.resize(4);
    // Source -> junction -> straight / side, identical hydraulic exits.
    for (int i = 0; i < 4; ++i) {
        auto& g = s.gas_compartments[i];
        g.id = "gas" + std::to_string(i);
        g.volume_m3 = 1e-6;
        g.initial_temperature_k = 400;
        g.initial_mass_kg = (i == 0 ? 3e5 : 1e5) * g.volume_m3 / (287 * 400);
    }
    for (int i = 0; i < 3; ++i) {
        GasChannel e;
        e.id = "edge" + std::to_string(i);
        e.from = i == 0 ? 0 : 1;
        e.to = i == 0 ? 1 : i + 1;
        e.flow_direction = i == 2 ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
        e.discharge_coefficient = .7;
        e.inertial_length_m = .01;
        s.gas_channels.push_back(e);
    }
    return s;
}
struct Fixture {
    Scenario scene;
    ThermalMesh thermal;
    MassMesh mass;
    std::unique_ptr<CudaGasTransport> solver;
    Buffer<GasState> input, output;
    Buffer<GasChannelState> channels;
    std::vector<GasState> initial;
    std::vector<GasChannelState> initial_channels;
    explicit Fixture(bool inertia) : Fixture(branch(inertia)) {}
    explicit Fixture(Scenario config)
        : scene(std::move(config)), input(scene.gas_compartments.size()),
          output(scene.gas_compartments.size()), channels(scene.gas_channels.size()) {
        mass.bindings.resize(scene.gas_compartments.size());
        solver = std::make_unique<CudaGasTransport>(scene, thermal, mass);
        for (const auto& g : scene.gas_compartments) {
            GasState v;
            v.mass_kg = g.initial_mass_kg;
            v.temperature_k = g.initial_temperature_k;
            v.free_volume_m3 = g.volume_m3;
            v.pressure_pa = v.mass_kg * 287 * v.temperature_k / v.free_volume_m3;
            v.energy_j = v.mass_kg * 1000 * (v.temperature_k - 298.15);
            v.chemical_j = v.mass_kg * 1e6;
            v.oxidizer_kg = v.mass_kg * .2;
            v.vapor_kg = v.mass_kg * .1;
            v.latent_j = v.vapor_kg * 2e5;
            initial.push_back(v);
        }
        initial_channels.resize(scene.gas_channels.size());
        for (auto& c : initial_channels) {
            c.open = true;
            c.effective_area_m2 = 2e-8;
        }
        reset_inputs();
    }
    void reset_inputs() {
        input.put(initial);
        channels.put(initial_channels);
    }
    void prepare(double dt = .001) {
        solver->prepare(input.p, output.p, nullptr, channels.p, dt);
    }
    void step(double dt = .001) {
        prepare(dt);
        solver->commit();
        std::swap(input.p, output.p);
    }
};
void balances(const Fixture& f) {
    const auto end = f.input.get();
    const auto edges = f.channels.get();
    const auto momentum = f.solver->directional_memory();
    double total[6]{};
    for (std::size_t i = 0; i < end.size(); ++i) {
        const auto& a = f.initial[i];
        const auto& b = end[i];
        require(b.mass_kg > 0 && b.energy_j > 0 && b.chemical_j >= 0 && b.oxidizer_kg >= 0,
                "negative inventory");
        const double delta[]{b.mass_kg - a.mass_kg,       b.energy_j - a.energy_j,
                             b.chemical_j - a.chemical_j, b.oxidizer_kg - a.oxidizer_kg,
                             b.vapor_kg - a.vapor_kg,     b.latent_j - a.latent_j};
        double ledger[6]{};
        for (std::size_t e = 0; e < edges.size(); ++e) {
            const auto& c = edges[e];
            const auto& topology = f.scene.gas_channels[e];
            const double sign = topology.from == int(i) ? -1 : topology.to == int(i) ? 1 : 0;
            const double x[]{c.transferred_kg,          c.transferred_energy_j, c.transferred_chemical_j,
                             c.transferred_oxidizer_kg, c.transferred_vapor_kg, c.transferred_latent_j};
            for (int k = 0; k < 6; ++k)
                ledger[k] += sign * x[k];
            if (sign != 0. && !momentum.empty())
                ledger[1] -= .5 * momentum[e].kinetic_j;
        }
        const double scale[]{a.mass_kg, a.energy_j, a.chemical_j, a.oxidizer_kg, a.vapor_kg, a.latent_j};
        for (int k = 0; k < 6; ++k) {
            require(std::abs(delta[k] - ledger[k]) < 1e-9 * scale[k], "directional channel ledger");
            total[k] += delta[k];
        }
    }
    for (const auto& m : momentum)
        total[1] += m.kinetic_j;
    for (double value : total)
        require(std::abs(value) < 1e-10, "global inventory balance");
}

void equal(const std::vector<GasState>& a,const std::vector<GasState>& b) {
    require(a.size()==b.size(),"state count");
    for(std::size_t i=0;i<a.size();++i)
        require(a[i].mass_kg==b[i].mass_kg && a[i].energy_j==b[i].energy_j &&
          a[i].chemical_j==b[i].chemical_j && a[i].oxidizer_kg==b[i].oxidizer_kg &&
          a[i].vapor_kg==b[i].vapor_kg && a[i].latent_j==b[i].latent_j,"six-state replay mismatch");
}
int main(int argc,char** argv){try {
 require(argc==2||argc==3,"symbolic argument required; optional failure capture prefix");require(setenv("BATTERY_GLOBAL_ENDPOINT_SYMBOLIC",argv[1],1)==0,"symbolic environment");
 for(bool mixing:{false,true}) {
  auto s=branch(false);auto& m=s.gas_model;m.colored_kawasaki_transport=true;m.implicit_network_mixing=true;m.global_endpoint_max_stages=256;m.global_endpoint_strata=65536;m.coupled_transport_interval_s=.025;s.settings.minimum_dt_s=.005;
  s.gas_compartments.resize(6);for(int i=0;i<6;++i){auto& g=s.gas_compartments[i];g.id="gas"+std::to_string(i);g.volume_m3=1e-6;g.initial_temperature_k=400.;g.initial_mass_kg=(i==0?3e5:1e5)*1e-6/(287.*400.);}
  s.gas_channels.clear();for(auto [a,b]:std::vector<std::pair<int,int>>{{0,1},{1,2},{2,3},{4,5}}){GasChannel e;e.id="edge"+std::to_string(s.gas_channels.size());e.from=a;e.to=b;e.discharge_coefficient=.7;e.mixing_length_m=.01;s.gas_channels.push_back(e);}
  m.mixing_diffusivity_m2_s=mixing?1e-5:0.;m.mixing_flow_fraction=mixing?.1:0.;
  if(argc==3&&!mixing){
   auto strict=s;strict.gas_model.global_endpoint_max_stages=2;strict.gas_model.global_endpoint_accuracy_factor=1e-12;
   Fixture failed(strict);const auto before=failed.solver->save_state();
   require(setenv("BATTERY_GAS_FAILURE_SNAPSHOT",argv[2],1)==0,"failure capture environment");
   bool rejected=false;try{failed.prepare(.025);}catch(const std::exception& e){rejected=std::string(e.what()).find("convergence budget exhausted")!=std::string::npos;}
   require(rejected&&failed.solver->save_state()==before,"failed window changed accepted state or wrong failure");
   const auto folder=std::filesystem::path(std::string(argv[2])+".global-inputs");
   std::ifstream record(folder/"manifest.json");const auto metadata=nlohmann::json::parse(record);
   require(metadata.at("complete")==true&&metadata.at("accepted")==false,"incomplete failure capture");
   std::ifstream original_file(folder/"gas-input.bin",std::ios::binary);const std::string original((std::istreambuf_iterator<char>(original_file)),{});
   require(!original.empty(),"missing failed gas input");
   try{failed.prepare(.025);}catch(const std::exception&){}
   std::ifstream repeated_file(folder/"gas-input.bin",std::ios::binary);const std::string repeated((std::istreambuf_iterator<char>(repeated_file)),{});
   require(original==repeated&&failed.solver->save_state()==before,"failure retry overwrote capture or committed state");
   unsetenv("BATTERY_GAS_FAILURE_SNAPSHOT");
   std::cout<<"exact failed window captured; retry preserves original capture and committed state\n"<<std::flush;
  }
  Fixture f(s);for(int i=0;i<4;++i)f.step(.05);balances(f);
  SolverProfile profile;f.solver->statistics(profile);require(profile.gas_endpoint_iterations>0,"global nonlinear operator not executed");
  const auto state=f.solver->save_state();const auto input=f.input.get();const auto channels=f.channels.get();f.prepare(.05);const auto first=f.output.get();const auto first_channels=f.channels.get();require(f.solver->save_state()==state,"candidate changed committed RNG");
  f.channels.put(channels);f.prepare(.05);equal(first,f.output.get());const auto again=f.channels.get();for(size_t e=0;e<again.size();++e)require(again[e].transferred_kg==first_channels[e].transferred_kg && again[e].transferred_energy_j==first_channels[e].transferred_energy_j,"retry changed face ledger");
  Fixture resumed(s);resumed.solver->restore_state(state);require(resumed.solver->save_state()==state,"global checkpoint roundtrip");resumed.input.put(input);resumed.channels.put(channels);resumed.step(.05);equal(first,resumed.input.get());
  for(int kind=0;kind<4;++kind){auto bad=s;if(kind==0)bad.gas_model.global_endpoint_max_stages=0;if(kind==1)bad.gas_model.global_endpoint_max_stages=128;if(kind==2)bad.gas_model.global_endpoint_strata=32768;if(kind==3)bad.gas_model.global_endpoint_accuracy_factor=.5;Fixture other(bad);const auto before=other.solver->save_state();bool rejected=false;try{other.solver->restore_state(state);}catch(const std::exception&){rejected=true;}require(rejected&&other.solver->save_state()==before,"incompatible global checkpoint not rejected atomically");}
  bool rejected=false;try{resumed.solver->set_colored_kawasaki(false);}catch(const std::exception&){rejected=true;}require(rejected&&resumed.solver->colored_kawasaki(),"global MC silently switched off");
  auto old=s;old.gas_model.global_endpoint_max_stages=0;Fixture legacy(old);const auto legacy_state=legacy.solver->save_state();rejected=false;try{resumed.solver->restore_state(legacy_state);}catch(const std::exception&){rejected=true;}require(rejected,"old core checkpoint silently resumed");
  auto unsupported=s;unsupported.gas_model.directional_inertia=true;rejected=false;try{Fixture other(unsupported);}catch(const std::exception&){rejected=true;}require(rejected,"unqualified momentum memory silently accepted");
  auto closed=resumed.channels.get();for(auto& e:closed){e.open=false;e.effective_area_m2=0.;}resumed.channels.put(closed);const auto before=resumed.input.get();resumed.step(.025);const auto after=resumed.input.get();for(size_t i=0;i<before.size();++i)require(std::abs(after[i].mass_kg/before[i].mass_kg-1.)<1e-13&&std::abs(after[i].energy_j/before[i].energy_j-1.)<1e-13,"closed network changed inventory");
  std::cout<<"global mixing="<<mixing<<": six local/global ledgers, physical50ms subdivided only at existing25ms coupling, retries, checkpoint, old-core/memory rejection, closed network passed\n"<<std::flush;
 }
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
