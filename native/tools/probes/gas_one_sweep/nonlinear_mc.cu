#include <cuda_runtime.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "battery_native/gas/transport/stratified_counts.hpp"

// Diagnostic endpoint sampling of a previously calculated interval operator.
// Coefficient generation is NOT timed by the CUDA benchmark. No production
// kernel calls this file. Its mass/energy covariance and flow memory have NOT
// been shown equivalent to the original finite-parcel Boltzmann process.
namespace {
using Json=nlohmann::json;
void check(cudaError_t e) {if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
void require(bool ok,const char* text){if(!ok)throw std::runtime_error(text);}
// Forest endpoints determine currents. Cycles require explicit conditional
// path-current weights; never substitute a spanning-tree route for circulation.
constexpr int max_edges=6;
struct Input {
    double mass_p[4][4],heat_p[4][4],mass_cdf[4][4],heat_cdf[4][4];
    double initial[6][4],capacity[4],volume[4],dt;
    double current[2][max_edges][4][4]; // M[e,d,s]/P[d,s], prepared once
    int edges,from[max_edges],to[max_edges],cut_mask[max_edges];
    bool bridge;
};
struct Output {double value[6][4],face[6][max_edges],face_flow[max_edges];};
__device__ double uniform(unsigned long long x) {
    x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;x^=x>>31;
    return (double(x>>12)+.5)*0x1p-52;
}
__device__ int destination(const double p[4][4],int source,double u) {
    double sum=p[0][source];int dest=0;
    while(dest<3 && u>=sum)sum+=p[++dest][source];
    return dest;
}
template<bool Counted, bool Ledger=false>
__global__ void sample(const __grid_constant__ Input input,Output* outputs,int replicas,int packets) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=replicas)return;
    Output result{};
    for(int source=0;source<4;++source) {
        const double shift=uniform((static_cast<unsigned long long>(i)*4+source)^0x35c6ad32ULL);
        if constexpr(Counted) {
            int previous_m=0,previous_e=0;
            for(int dest=0;dest<4;++dest) {
                const int cm=dest==3?packets:battery::gas_sampling::count_below(input.mass_cdf[dest][source],shift,packets);
                const int ce=dest==3?packets:battery::gas_sampling::count_below(input.heat_cdf[dest][source],shift,packets);
                for(int f=0;f<6;++f) {
                    const double amount=input.initial[f][source]*
                        double(f==1?ce-previous_e:cm-previous_m)/packets;
                    result.value[f][dest]+=amount;
                    if constexpr(Ledger)
                        if(input.bridge)
                            for(int e=0;e<input.edges;++e)
                                result.face[f][e]+=amount*input.current[f==1?1:0][e][dest][source];
                }
                previous_m=cm;previous_e=ce;
            }
        } else {
            for(int packet=0;packet<packets;++packet) {
                double u=(packet+shift)/packets;
                int mass=destination(input.mass_p,source,u);
                int heat=destination(input.heat_p,source,u);
                for(int f=0;f<6;++f)
                    result.value[f][f==1?heat:mass]+=input.initial[f][source]/packets;
            }
        }
    }
    if constexpr(Ledger) {
        for(int e=0;e<input.edges;++e) {
            if(!input.bridge) for(int f=0;f<6;++f)
                for(int node=0;node<4;++node)
                    if(input.cut_mask[e] & (1<<node))
                        result.face[f][e]+=result.value[f][node]-input.initial[f][node];
            // Identical integral for continuity and face-flow observation.
            // A cyclic bridge conditions its mean current on sampled endpoints;
            // this does NOT qualify its covariance or kinetic/Sik feedback.
            result.face_flow[e]=result.face[0][e]/input.dt;
        }
    }
    outputs[i]=result;
}

void prepare(Input& input,const Json& j) {
    input.dt=j["dt_s"]; input.edges=j["edges"].size();
    input.bridge=j.contains("mass_bridge") && j.contains("energy_bridge");
    require(input.edges<=max_edges,"Too many faces for four-node probe");
    for(int e=0;e<input.edges;++e){
        input.from[e]=j["edges"][e][0];input.to[e]=j["edges"][e][1];
        require(input.from[e]>=0 && input.from[e]<4 && input.to[e]>=0 && input.to[e]<4 && input.from[e]!=input.to[e],"Invalid face");
    }
    if(!input.bridge) for(int e=0;e<input.edges;++e) {
        int mask=1<<input.to[e];
        for(int pass=0;pass<4;++pass)
            for(int k=0;k<input.edges;++k) if(k!=e)
                if(mask&((1<<input.from[k])|(1<<input.to[k])))
                    mask|=(1<<input.from[k])|(1<<input.to[k]);
        require(!(mask&(1<<input.from[e])),"Cyclic graph needs a bridge/circulation law, not a cut ledger");
        input.cut_mask[e]=mask;
    }
    if(input.bridge) for(int f=0;f<2;++f) {
        const auto& bridge=j[f==0?"mass_bridge":"energy_bridge"];
        for(int d=0;d<4;++d) for(int s=0;s<4;++s) {
            const double p=f==0?input.mass_p[d][s]:input.heat_p[d][s];
            require(std::abs(double(bridge["probability"][d][s])-p)<1e-11,"Bridge has different endpoint law");
            double div[4]{};
            for(int e=0;e<input.edges;++e) {
                const double pos=bridge["positive"][e][d][s],neg=bridge["negative"][e][d][s];
                require(std::isfinite(pos) && std::isfinite(neg) && pos>=0. && neg>=0.,"Invalid conditional path weight");
                require(p>0. || (pos==0. && neg==0.),"Impossible endpoint has path current");
                input.current[f][e][d][s]=p>0.?(pos-neg)/p:0.;
                div[input.from[e]]-=pos-neg;div[input.to[e]]+=pos-neg;
            }
            for(int node=0;node<4;++node)
                require(std::abs(div[node]-((node==d?1.:0.)-(node==s?1.:0.))*p)<1e-9,"Bridge violates conditional continuity");
        }
    }
    for(int source=0;source<4;++source) {
        double m=0.,h=0.;
        for(int dest=0;dest<4;++dest) {
            m+=input.mass_p[dest][source];h+=input.heat_p[dest][source];
            input.mass_cdf[dest][source]=m;input.heat_cdf[dest][source]=h;
        }
    }
}
void reject_cycle_check() {
    Input input{};
    const Json cycle={{"dt_s",.2},{"edges",{{0,1},{1,2},{2,0}}}};
    bool rejected=false;
    try {prepare(input,cycle);} catch(const std::runtime_error& e) {
        rejected=std::string(e.what()).find("Cyclic graph")!=std::string::npos;
    }
    require(rejected,"Must not apply a forest face ledger to a cyclic graph");
}
} // namespace

int main(int argc,char**argv) {try {
    reject_cycle_check();
    if(argc<2 || argc>3)throw std::runtime_error("Usage: gas_interval_mc_probe nonlinear-results.jsonl [method]");
    const std::string method=argc==3?argv[2]:"radau7";
    constexpr int replicas=65536;
    Output* device;check(cudaMalloc(&device,replicas*sizeof(Output)));
    std::vector<Output> outputs(replicas);
    std::vector<Output> original(replicas);
    cudaEvent_t begin,end;check(cudaEventCreate(&begin));check(cudaEventCreate(&end));
    std::ifstream file(argv[1]);require(bool(file),"Cannot read interval operators");
    std::string line;int cases=0,accuracy_failures=0;
    while(std::getline(file,line)) {
        auto j=Json::parse(line);
        if(j.value("method","")!=method || j.contains("failed"))continue;
        Input input{};
        for(int i=0;i<4;++i) {
            input.initial[0][i]=j["initial"][i];input.initial[1][i]=j["initial"][i+4];
            input.initial[2][i]=(i==0?1.:0.); // a fuel tracer; cannot cross a closed face
            input.initial[3][i]=.2*input.initial[0][i];
            input.initial[4][i]=.1*input.initial[0][i];
            input.initial[5][i]=.3*input.initial[0][i];
            input.capacity[i]=j["solid_capacity"][i];input.volume[i]=j["volumes"][i];
            for(int k=0;k<4;++k) {
                input.mass_p[i][k]=j["mass_operator"][i][k];
                input.heat_p[i][k]=j["energy_operator"][i][k];
                require(input.mass_p[i][k]>=0. && input.heat_p[i][k]>=0.,"Negative probability: reject closure, do not clip");
            }
        }
        for(int source=0;source<4;++source) {
            double m=0.,e=0.;for(int dest=0;dest<4;++dest){m+=input.mass_p[dest][source];e+=input.heat_p[dest][source];}
            require(std::abs(m-1.)<1e-12 && std::abs(e-1.)<1e-12,"Transition not conservative");
        }
        prepare(input,j);
        for(int packets:{32,128}) {
            sample<false><<<(replicas+127)/128,128>>>(input,device,replicas,packets); // warm-up
            check(cudaGetLastError());check(cudaDeviceSynchronize());
            check(cudaEventRecord(begin));
            for(int repeat=0;repeat<5;++repeat) sample<false><<<(replicas+127)/128,128>>>(input,device,replicas,packets);
            check(cudaEventRecord(end));check(cudaEventSynchronize(end));
            float original_elapsed;check(cudaEventElapsedTime(&original_elapsed,begin,end));original_elapsed/=5;
            check(cudaMemcpy(original.data(),device,replicas*sizeof(Output),cudaMemcpyDeviceToHost));
            sample<true,true><<<(replicas+127)/128,128>>>(input,device,replicas,packets);
            check(cudaGetLastError());check(cudaDeviceSynchronize());
            check(cudaEventRecord(begin));
            for(int repeat=0;repeat<5;++repeat)sample<true,true><<<(replicas+127)/128,128>>>(input,device,replicas,packets);
            check(cudaGetLastError());check(cudaEventRecord(end));check(cudaEventSynchronize(end));
            float elapsed;check(cudaEventElapsedTime(&elapsed,begin,end));elapsed/=5;
            check(cudaMemcpy(outputs.data(),device,replicas*sizeof(Output),cudaMemcpyDeviceToHost));
            Output mean{};double mean_t[4]{},mean_p[4]{},t_square[4]{},p_square[4]{};
            double balance=0.,error=0.,t_error=0.,p_error=0.,t_mc_bias=0.,t_bound=0.,p_bound=0.;
            double replay_error=0.,face_residual=0.,memory_residual=0.;
            double mean_face[6][max_edges]{};
            for(const auto& out:outputs) {
                const auto& old=original[&out-outputs.data()];
                for(int f=0;f<6;++f) {
                    double before=0.,after=0.;
                    for(int i=0;i<4;++i) {
                        require(out.value[f][i]>=0.,"Negative endpoint inventory");
                        mean.value[f][i]+=out.value[f][i]/replicas;
                        before+=input.initial[f][i];after+=out.value[f][i];
                    }
                    balance=std::max(balance,std::abs(before-after)/before);
                    for(int i=0;i<4;++i) {
                        replay_error=std::max(replay_error,std::abs(out.value[f][i]-old.value[f][i])/before);
                        double divergence=0.;
                        for(int e=0;e<input.edges;++e)
                            divergence+=(input.to[e]==i?1.:input.from[e]==i?-1.:0.)*out.face[f][e];
                        face_residual=std::max(face_residual,
                            std::abs(out.value[f][i]-input.initial[f][i]-divergence)/before);
                    }
                    for(int e=0;e<input.edges;++e)mean_face[f][e]+=out.face[f][e]/replicas;
                }
                for(int e=0;e<input.edges;++e)
                    memory_residual=std::max(memory_residual,std::abs(out.face_flow[e]*input.dt-out.face[0][e]));
                for(int i=0;i<4;++i) {
                    require(out.value[0][i]>0.,"Vacuum in nonlinear endpoint test");
                    double t=out.value[1][i]/(out.value[0][i]+input.capacity[i]);
                    const double temperature=300.*t,pressure=out.value[0][i]*t/input.volume[i];
                    mean_t[i]+=temperature/replicas;mean_p[i]+=pressure/replicas;
                    t_square[i]+=temperature*temperature/replicas;p_square[i]+=pressure*pressure/replicas;
                }
                if(j["case"]=="blocked")
                    require(out.value[2][2]==0. && out.value[2][3]==0.,"Endpoint leaked tracer through closed face");
            }
            for(int f=0;f<6;++f) {
                double total=0.;for(int i=0;i<4;++i)total+=input.initial[f][i];
                for(int i=0;i<4;++i) {
                    double exact=0.;for(int k=0;k<4;++k)
                        exact+=(f==1?input.heat_p[i][k]:input.mass_p[i][k])*input.initial[f][k];
                    error=std::max(error,std::abs(exact-mean.value[f][i])/total);
                }
            }
            for(int i=0;i<4;++i) {
                double expected_t=j["reference_k"][i];
                double interval_t=j["temperature_k"][i];
                t_error=std::max(t_error,std::abs(mean_t[i]-expected_t)/expected_t);
                t_mc_bias=std::max(t_mc_bias,std::abs(mean_t[i]-interval_t)/interval_t);
                // Pressure reference is saved independently by the Python probe.
                double expected_p=j["reference_pressure"][i];
                p_error=std::max(p_error,std::abs(mean_p[i]-expected_p)/expected_p);
                const double st=std::sqrt(std::max(0.,t_square[i]-mean_t[i]*mean_t[i])/(replicas-1));
                const double sp=std::sqrt(std::max(0.,p_square[i]-mean_p[i]*mean_p[i])/(replicas-1));
                t_bound=std::max(t_bound,(std::abs(mean_t[i]-expected_t)+4.*st)/expected_t);
                p_bound=std::max(p_bound,(std::abs(mean_p[i]-expected_p)+4.*sp)/expected_p);
            }
            require(balance<1e-12,"Endpoint ledger failed");
            require(replay_error<1e-12,"Counted sampler changed a seeded realization");
            require(face_residual<1e-12 && memory_residual<1e-12,"Face ledger / direction-memory integral failed");
            double face_mean_error=0.;
            for(int f=0;f<6;++f) {
                double total=0.;for(double v:input.initial[f])total+=v;
                const auto& op=j[f==1?"energy_face_operator":"mass_face_operator"];
                for(int e=0;e<input.edges;++e) {
                    double exact=0.;for(int source=0;source<4;++source)exact+=double(op[e][source])*input.initial[f][source];
                    face_mean_error=std::max(face_mean_error,std::abs(mean_face[f][e]-exact)/total);
                }
            }
            require(face_mean_error<.001,"Face mean differs from integrated physical flux");
            require(error<.001,"Mean endpoint inventory differs from interval operator");
            const bool accurate=t_bound<.01 && p_bound<.01;
            if(!accurate)++accuracy_failures;
            std::cout<<Json{{"case",j["case"]},{"dt_s",j["dt_s"]},{"packets",packets},{"replicas",replicas},
                {"max_inventory_mean_error_over_total",error},{"max_temperature_relative_error",t_error},
                {"max_pressure_relative_error",p_error},{"max_temperature_sampling_bias",t_mc_bias},
                {"temperature_error_bound_4sem",t_bound},{"pressure_error_bound_4sem",p_bound},
                {"max_balance_error",balance},{"sampling_and_face_ledgers_cuda_ms",elapsed},
                {"face_current_law",input.bridge?"endpoint_conditioned_mean_path":"forest_cut"},
                {"coefficient_cpu_wall_s",j.value("wall_s",0.)},
                {"original_packet_loop_cuda_ms",original_elapsed},{"sampler_speedup",original_elapsed/elapsed},
                {"seeded_sampler_difference",replay_error},{"max_face_continuity_error",face_residual},
                {"max_face_mean_error_over_total",face_mean_error},{"memory_face_integral_error",memory_residual},
                {"within_one_percent",accurate}}.dump()<<'\n';
        }
        ++cases;
    }
    require(cases==20,"Expected 20 qualified interval operators");
    check(cudaFree(device));check(cudaEventDestroy(begin));check(cudaEventDestroy(end));
    std::cout<<Json{{"production_enabled",false},{"cases",cases},{"accuracy_failures",accuracy_failures},
        {"scope","Endpoint sampling and face-current first moments only; GPU coefficients, current variance and nonlinear momentum feedback unqualified"}}.dump()<<'\n';
    return accuracy_failures?2:0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
