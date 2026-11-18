#include "../../../core/src/gas/transport/colored_kawasaki.cuh"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// Test-only refinement of the ACTUAL parcel law. Repeated small reference
// steps below are not a candidate large-step method or production fallback.
namespace {
namespace kg=battery::kawasaki;
namespace bg=battery::batched_gas;
using Json=nlohmann::json;
constexpr int replicas=8192;
struct Input {kg::Node nodes[4];kg::Edge edges[3];int edge_count;};
struct Output {double t[4],p[4],mass_error,energy_error;unsigned long long saturated,sweeps;};
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}

__global__ void integrate(Input input,Output* result,double step,double duration,double fraction,int cap=1) {
    const int index=blockIdx.x*blockDim.x+threadIdx.x;
    if(index>=replicas)return;
    kg::Settings settings;settings.packet_fraction=fraction;
    battery::GasModel model;model.kawasaki_seed=16729+index;
    model.mixing_diffusivity_m2_s=0.;model.mixing_flow_fraction=0.;
    kg::Node nodes[4];for(int i=0;i<4;++i)nodes[i]=input.nodes[i];
    kg::Clock clocks[3]{};battery::GasChannelState channels[3]{};
    battery::gas_direction::Arrival arrivals[4]{};
    for(int e=0;e<input.edge_count;++e){channels[e].open=true;channels[e].effective_area_m2=input.edges[e].area;}
    result[index].saturated=0;result[index].sweeps=0;
    const int steps=int(duration/step+.5);
    for(int n=0;n<steps;++n) {
        unsigned sweeps=1;
        if(cap>1)for(int e=0;e<input.edge_count;++e) {
            const auto edge=input.edges[e];
            const auto link=bg::kawasaki_connection(nodes[edge.a],nodes[edge.b],edge,settings,model,step,
                nullptr,nullptr,arrivals[edge.a],arrivals[edge.b],nullptr,0.);
            sweeps=max(sweeps,battery::gas_sampling::requested_sweeps(link.s.attempt_rate,step));
        }
        sweeps=min(sweeps,unsigned(cap));result[index].sweeps+=sweeps;
        const double substep=step/sweeps;
        for(unsigned pass=0;pass<sweeps;++pass) {
        int order[2];bg::shuffle_kawasaki_maps(order,2,model.kawasaki_seed,clocks[0].batches);
        for(int visit=0;visit<2;++visit)
            for(int e=0;e<input.edge_count;++e) {
                // Path coloring: 01 and 23 are disjoint, 12 is the other map.
                const auto edge=input.edges[e];
                if((edge.a==1?1:0)!=order[visit])continue;
                bg::Proposal proposal{};
                bg::colored_pair(e,nodes,edge,channels[e],clocks[e],settings,model,substep,step,
                    proposal,nullptr,nullptr,arrivals,&result[index].saturated);
            }
        }
    }
    double m=0.,em=0.,mass=0.,energy=0.;
    for(int i=0;i<4;++i) {
        result[index].t[i]=kg::temperature(nodes[i],settings);
        result[index].p[i]=kg::pressure(nodes[i],settings)/101325.;
        m+=nodes[i].mass-input.nodes[i].mass;em+=nodes[i].energy-input.nodes[i].energy;
        mass+=input.nodes[i].mass;energy+=input.nodes[i].energy;
    }
    result[index].mass_error=fabs(m)/mass;result[index].energy_error=fabs(em)/energy;
}
}
int main(int argc,char**argv){try {
    if(argc!=3 && argc!=4)throw std::runtime_error("Usage: gas_interval_reference results.jsonl case [scan]");
    const bool scan=argc==4 && std::string(argv[3])=="scan";
    if(argc==4 && !scan)throw std::runtime_error("Unknown probe mode");
    std::ifstream file(argv[1]);if(!file)throw std::runtime_error("Cannot open fixtures");
    std::string line;Json fixture;
    while(std::getline(file,line)){
        const auto j=Json::parse(line);
        if(j.value("case","")==argv[2] && j.value("dt_s",0.)==.2 && j.contains("initial")){fixture=j;break;}
    }
    if(fixture.is_null())throw std::runtime_error("No requested fixture");
    Input input{};constexpr double mass_ref=101325.*1e-7/(287.*300.),energy_ref=1000.*mass_ref*300.;
    for(int i=0;i<4;++i) {
        auto& n=input.nodes[i];n.mass=mass_ref*double(fixture["initial"][i]);
        n.energy=energy_ref*double(fixture["initial"][i+4]);n.volume=1e-7*double(fixture["volumes"][i]);
        n.solid_capacity=mass_ref*1000.*double(fixture["solid_capacity"][i]);
    }
    for(int i=0;i<3;++i) {
        if(std::string(argv[2])=="blocked" && i==1)continue;
        auto& e=input.edges[input.edge_count++];e.a=i;e.b=i+1;
        e.area=1e-8*fixture.value("conductance_scale",1.);e.cd=.7;
    }
    Output* device;check(cudaMalloc(&device,replicas*sizeof(Output)));
    std::vector<Output> host(replicas);cudaEvent_t start,end;
    check(cudaEventCreate(&start));check(cudaEventCreate(&end));
    const std::vector<double> fractions=scan?std::vector<double>{1./512.}:std::vector<double>{.03125,.001953125};
    const std::vector<double> steps=scan?std::vector<double>{.2,.025,.005}:std::vector<double>{.00005,.0000125};
    const std::vector<int> caps=scan?std::vector<int>{1,2,4,8,16,32,64,128,256}:std::vector<int>{1};
    for(double fraction:fractions)for(double step:steps)for(int cap:caps) {
        check(cudaEventRecord(start));integrate<<<replicas/128,128>>>(input,device,step,.2,fraction,cap);
        check(cudaGetLastError());check(cudaEventRecord(end));check(cudaEventSynchronize(end));
        float elapsed;check(cudaEventElapsedTime(&elapsed,start,end));
        check(cudaMemcpy(host.data(),device,host.size()*sizeof(Output),cudaMemcpyDeviceToHost));
        double t[4]{},t2[4]{},p[4]{},p2[4]{},balance=0.;unsigned long long saturation=0,sweep_count=0;
        for(const auto& r:host) {
            for(int i=0;i<4;++i){t[i]+=r.t[i]/replicas;t2[i]+=r.t[i]*r.t[i]/replicas;p[i]+=r.p[i]/replicas;p2[i]+=r.p[i]*r.p[i]/replicas;}
            saturation+=r.saturated;sweep_count+=r.sweeps;balance=std::max({balance,r.mass_error,r.energy_error});
        }
        double error=0.,bound=0.,pressure_error=0.,pressure_bound=0.;std::array<double,4> sem{},psem{};
        for(int i=0;i<4;++i) {
            const double reference=fixture["reference_k"][i];
            sem[i]=std::sqrt(std::max(0.,t2[i]-t[i]*t[i])/(replicas-1));
            error=std::max(error,std::abs(t[i]-reference)/reference);
            bound=std::max(bound,(std::abs(t[i]-reference)+4.*sem[i])/reference);
            const double pref=fixture["reference_pressure"][i];
            psem[i]=std::sqrt(std::max(0.,p2[i]-p[i]*p[i])/(replicas-1));
            pressure_error=std::max(pressure_error,std::abs(p[i]-pref)/pref);
            pressure_bound=std::max(pressure_bound,(std::abs(p[i]-pref)+4.*psem[i])/pref);
        }
        std::cout<<Json{{"case",argv[2]},{"step_s",step},{"fraction",fraction},{"replicas",replicas},
            {"temperature_k",t},{"temperature_sem_k",sem},{"pressure_relative_atm",p},
            {"temperature_relative_error",error},{"temperature_bound_4sem",bound},
            {"pressure_relative_error",pressure_error},{"pressure_bound_4sem",pressure_bound},
            {"sweep_budget",cap},{"mean_sweeps",double(sweep_count)/replicas},
            {"saturated_visits",saturation},{"max_balance_error",balance},{"cuda_ms",elapsed},
            {"production_pair_reference",!scan},{"candidate_large_step",scan}}.dump()<<std::endl;
        if(balance>1e-10 || (!scan && saturation))throw std::runtime_error("Reference ledger/saturation failure");
    }
    check(cudaFree(device));check(cudaEventDestroy(start));check(cudaEventDestroy(end));
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
