#include "battery_native/gas/transport/finite_endpoint_transfer.hpp"
#include "battery_native/gas/transport/statistical_map_bank.hpp"
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>
#include <numeric>
#include <vector>
namespace kg=battery::kawasaki;
namespace ep=battery::gas_endpoint;
namespace maps=battery::gas_sampling;
using J=nlohmann::json;
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
struct Stats {int failed=0;unsigned long long iterations=0,promotions=0,visits=0;
    kg::Node fail_a{},fail_b{};double fail_dt=0.;int fail_window=0,fail_visit=0;};
__global__ void evolve(int count,int edge_count,const kg::Node* initial,const kg::Edge* edges,
    kg::Node* all,ep::Transfer* ledgers,Stats* statistics,const int* offsets,const int* ids,
    int bank_count,int slots,const double* exposures,int draws,int stages,int packets,double dt,int windows,
    kg::Settings settings,unsigned long long seed,bool mixed,bool mean_only) {
    const int replica=blockIdx.x,tid=threadIdx.x;
    kg::Node* nodes=all+replica*count;ep::Transfer* ledger=ledgers+replica*edge_count;
    __shared__ int order[8192],failed;
    if(tid==0){failed=0;statistics[replica]={};}
    for(int i=tid;i<count;i+=blockDim.x)nodes[i]=initial[i];
    for(int e=tid;e<edge_count;e+=blockDim.x)ledger[e]={};
    __syncthreads();
    for(int window=0;window<windows;++window) {
        if(tid==0)maps::draw_maps(order,draws,bank_count,seed+replica,window);
        __syncthreads();
        for(int k=0;k<draws;++k) {
            const int map=order[k];
            for(int j=offsets[map]+tid;j<offsets[map+1];j+=blockDim.x) {
                const int e=ids[j];const auto edge=edges[e];
                if(!(edge.area>0. && edge.cd>0.))continue;
                const unsigned long long epoch=static_cast<unsigned long long>(window)*draws+k;
                const auto transfer=ep::transfer(nodes[edge.a],nodes[edge.b],edge,settings,
                    dt*exposures[e]/draws,stages,packets,kg::uniform(seed+replica,e,epoch,0),
                    kg::uniform(seed+replica,e,epoch,1),mixed,mean_only);
                if(!transfer.ok && atomicCAS(&failed,0,e+1)==0) {
                    auto& st=statistics[replica];st.fail_a=nodes[edge.a];st.fail_b=nodes[edge.b];
                    st.fail_dt=dt*exposures[e]/draws;st.fail_window=window;st.fail_visit=k;
                }
                auto& q=ledger[e];
                q.mass+=transfer.mass;q.energy+=transfer.energy;q.chemical+=transfer.chemical;
                q.oxidizer+=transfer.oxidizer;q.vapor+=transfer.vapor;q.latent+=transfer.latent;
                q.iterations+=transfer.iterations;q.promotions+=transfer.promotions;q.visits+=transfer.visits;
            }
            __syncthreads();
            if(failed)break;
        }
        if(failed)break;
    }
    if(tid==0) {
        auto& out=statistics[replica];out.failed=failed;
        for(int e=0;e<edge_count;++e){out.iterations+=ledger[e].iterations;
            out.promotions+=ledger[e].promotions;out.visits+=ledger[e].visits;}
    }
}
template<class T>T* upload(const std::vector<T>& v) {
    T* p=nullptr;check(cudaMalloc(&p,v.size()*sizeof(T)));
    check(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));return p;
}
std::array<double,6> fields(const kg::Node& n){return {n.mass,n.energy,n.chemical,n.oxidizer,n.vapor,n.latent};}
std::array<double,6> fields(const ep::Transfer& n){return {n.mass,n.energy,n.chemical,n.oxidizer,n.vapor,n.latent};}
int main(int argc,char**argv){try {
    if(argc<3 || argc>13)throw std::runtime_error("SNAPSHOT DRAWS [STAGES=4 PACKETS=4096 DT=.025 WINDOWS=1 REPLICAS=32 SEED=97531 MIXED=1 MEAN=0 PARTITIONS=32 AUGMENT=0]");
    const int draws=std::stoi(argv[2]),stages=argc>3?std::stoi(argv[3]):4,packets=argc>4?std::stoi(argv[4]):4096;
    const double dt=argc>5?std::stod(argv[5]):.025;
    const int windows=argc>6?std::stoi(argv[6]):1,replicas=argc>7?std::stoi(argv[7]):32;
    const auto seed=argc>8?std::stoull(argv[8]):97531ULL;
    const bool mixed=argc>9?std::stoi(argv[9])!=0:true,mean_only=argc>10?std::stoi(argv[10])!=0:false;
    const int partitions=argc>11?std::stoi(argv[11]):32;
    const bool augmented=argc>12?std::stoi(argv[12])!=0:false;
    if(draws<1||draws>8192||stages<1||stages>256||packets<1||packets>1000000||!(dt>0.)||
        windows<1||windows>10000||replicas<1||replicas>1024||partitions<1||partitions>128)
        throw std::runtime_error("Invalid numerical controls");
    std::ifstream file(argv[1]);J source=J::parse(file);
    if(source.value("directional_inertia",false))throw std::runtime_error("This isolated probe does not advance momentum memory");
    kg::Network network;network.settings.cv=source.at("cv");network.settings.R=source.at("R");
    for(const auto& n:source.at("nodes")) {
        kg::Node x;x.mass=n.at("mass");x.energy=n.at("energy");x.volume=n.at("volume");
        x.solid_capacity=n.at("solid_capacity");x.chemical=n.value("chemical",0.);x.oxidizer=n.value("oxidizer",0.);
        x.vapor=n.value("vapor",0.);x.latent=n.value("latent",0.);network.initial.push_back(x);
    }
    for(const auto& e:source.at("edges")) {
        kg::Edge x;x.a=e.at("a");x.b=e.at("b");x.area=e.at("area");x.cd=e.at("cd");
        x.stencil_weight=e.value("stencil_weight",1.);x.hydraulic_resistance_factor=e.value("hydraulic_resistance_factor",1.);
        network.edges.push_back(x);
    }
    auto bank=maps::build_map_bank(network,partitions,seed);
    const int n=network.initial.size(),ec=network.edges.size();
    // Diagnostic scheduling ablation: fill unused nodes in each matching,
    // using topology only. Unequal incidence is compensated by its EXACT
    // marginal probability, never by aperture/temperature/pressure weights.
    std::vector<int> counts(ec);
    if(augmented) {
        std::vector<int> new_ids,new_offsets{0};std::vector<std::pair<std::uint64_t,int>> priority;
        for(int e=0;e<ec;++e)priority.push_back({maps::map_hash(seed^maps::map_hash(e)),e});
        std::sort(priority.begin(),priority.end());
        for(int map=0;map<int(bank.offsets.size())-1;++map) {
            std::vector<bool> occupied(n);
            for(int j=bank.offsets[map];j<bank.offsets[map+1];++j) {
                const int e=bank.edges[j];new_ids.push_back(e);
                occupied[network.edges[e].a]=occupied[network.edges[e].b]=true;
            }
            const int shift=maps::map_bounded(maps::map_hash(seed^map^0x617567ULL),ec);
            for(int k=0;k<ec;++k) {
                const int e=priority[(k+shift)%ec].second;const auto& link=network.edges[e];
                if(occupied[link.a]||occupied[link.b])continue;
                occupied[link.a]=occupied[link.b]=true;new_ids.push_back(e);
            }
            new_offsets.push_back(new_ids.size());
        }
        bank.edges=std::move(new_ids);bank.offsets=std::move(new_offsets);
        for(int x:bank.offsets)bank.fingerprint=maps::map_hash(bank.fingerprint^unsigned(x));
        for(int x:bank.edges)bank.fingerprint=maps::map_hash(bank.fingerprint^unsigned(x));
    }
    for(int e:bank.edges)++counts[e];
    std::vector<double> edge_exposure(ec);
    for(int e=0;e<ec;++e)edge_exposure[e]=double(bank.offsets.size()-1)/counts[e];
    auto initial=upload(network.initial),nodes=upload(std::vector<kg::Node>(n*replicas));
    auto edges=upload(network.edges);auto ledger=upload(std::vector<ep::Transfer>(ec*replicas));
    auto offsets=upload(bank.offsets),ids=upload(bank.edges);auto stats=upload(std::vector<Stats>(replicas));
    auto exposures=upload(edge_exposure);
    cudaEvent_t start,end;check(cudaEventCreate(&start));check(cudaEventCreate(&end));
    check(cudaEventRecord(start));
    evolve<<<replicas,128>>>(n,ec,initial,edges,nodes,ledger,stats,offsets,ids,bank.offsets.size()-1,
        bank.slots,exposures,draws,stages,packets,dt,windows,network.settings,seed,mixed,mean_only);
    check(cudaGetLastError());check(cudaEventRecord(end));check(cudaEventSynchronize(end));
    float ms;check(cudaEventElapsedTime(&ms,start,end));
    std::vector<kg::Node> result(n*replicas);std::vector<ep::Transfer> flows(ec*replicas);std::vector<Stats> work(replicas);
    check(cudaMemcpy(result.data(),nodes,result.size()*sizeof(kg::Node),cudaMemcpyDeviceToHost));
    check(cudaMemcpy(flows.data(),ledger,flows.size()*sizeof(ep::Transfer),cudaMemcpyDeviceToHost));
    check(cudaMemcpy(work.data(),stats,work.size()*sizeof(Stats),cudaMemcpyDeviceToHost));
    std::vector<double> t(n),p(n),t2(n),p2(n),tsem(n),psem(n);
    std::array<double,6> max_balance{},max_face{};J failures=J::array();
    double iterations=0.,promotions=0.,visits=0.;
    for(int rep=0;rep<replicas;++rep) {
        if(work[rep].failed) {
            const auto node_json=[](const kg::Node& n){return J{{"mass",n.mass},{"energy",n.energy},
                {"volume",n.volume},{"solid_capacity",n.solid_capacity},{"chemical",n.chemical},
                {"oxidizer",n.oxidizer},{"vapor",n.vapor},{"latent",n.latent}};};
            failures.push_back({{"replica",rep},{"edge",work[rep].failed-1},
                {"a",node_json(work[rep].fail_a)},{"b",node_json(work[rep].fail_b)},
                {"pair_interval_s",work[rep].fail_dt},{"window",work[rep].fail_window},{"visit",work[rep].fail_visit}});
        }
        iterations+=work[rep].iterations;promotions+=work[rep].promotions;visits+=work[rep].visits;
        std::vector<std::array<double,6>> delta(n);std::array<double,6> total{},change{};
        for(int e=0;e<ec;++e)for(int k=0;k<6;++k) {
            const auto f=fields(flows[rep*ec+e]);delta[network.edges[e].a][k]-=f[k];delta[network.edges[e].b][k]+=f[k];
        }
        for(int i=0;i<n;++i) {
            const auto& node=result[rep*n+i];const auto a=fields(network.initial[i]),b=fields(node);
            const double ti=kg::temperature(node,network.settings),pi=kg::pressure(node,network.settings);
            t[i]+=ti/replicas;p[i]+=pi/replicas;t2[i]+=ti*ti/replicas;p2[i]+=pi*pi/replicas;
            for(int k=0;k<6;++k){total[k]+=a[k];change[k]+=b[k]-a[k];
                max_face[k]=std::max(max_face[k],std::abs(b[k]-a[k]-delta[i][k]));}
        }
        for(int k=0;k<6;++k)max_balance[k]=std::max(max_balance[k],std::abs(change[k])/std::max(1e-30,total[k]));
    }
    for(int i=0;i<n;++i)if(replicas>1){tsem[i]=std::sqrt(std::max(0.,t2[i]-t[i]*t[i])/(replicas-1));
        psem[i]=std::sqrt(std::max(0.,p2[i]-p[i]*p[i])/(replicas-1));}
    std::cout<<J{{"snapshot",argv[1]},{"nodes",n},{"edges",ec},{"bank_slots",bank.slots},
        {"bank_count",bank.offsets.size()-1},{"bank_fingerprint",bank.fingerprint},{"draws",draws},
        {"stages",stages},{"packets",packets},{"dt_s",dt},{"windows",windows},{"replicas",replicas},
        {"seed",seed},{"mixed",mixed},{"mean_only",mean_only},{"augmented",augmented},{"failures",failures},
        {"minimum_edge_exposure",*std::min_element(edge_exposure.begin(),edge_exposure.end())},
        {"maximum_edge_exposure",*std::max_element(edge_exposure.begin(),edge_exposure.end())},
        {"temperature_k",t},{"pressure_pa",p},{"temperature_sem",tsem},{"pressure_sem",psem},
        {"max_balance_relative",max_balance},{"max_face_residual",max_face},{"kernel_ms",ms},
        {"mean_iterations",iterations/replicas},{"mean_promotions",promotions/replicas},{"mean_pair_visits",visits/replicas}}.dump()<<'\n';
    for(void* ptr:{static_cast<void*>(initial),static_cast<void*>(nodes),static_cast<void*>(edges),
        static_cast<void*>(ledger),static_cast<void*>(offsets),static_cast<void*>(ids),static_cast<void*>(stats),static_cast<void*>(exposures)})check(cudaFree(ptr));
    check(cudaEventDestroy(start));check(cudaEventDestroy(end));return failures.empty()?0:2;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
