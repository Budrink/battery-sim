#include "../../core/src/gas/transport/colored_kawasaki.cuh"
#include "battery_native/gas/transport/statistical_map_bank.hpp"
#include <iostream>
#include <stdexcept>
#include <new>
#include <algorithm>
#include <vector>
namespace bg=battery::batched_gas;namespace kg=battery::kawasaki;namespace gs=battery::gas_sampling;
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
void require(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
struct Fixture {
    kg::Node nodes[4],next[4];kg::Edge edges[3];kg::Clock clocks[3]{};
    battery::GasChannelState channels[3]{};bg::Proposal proposals[3]{};bg::Control control;
    battery::gas_direction::Direction directions[3]{};battery::gas_direction::Memory memory[3]{};
    battery::gas_direction::Arrival arrivals[4]{};
    int adjacency[6]{0,0,1,1,2,2},node_offsets[5]{0,1,3,5,6};
    int starts[3]{0,2,3},ids[3]{0,2,1},order[64]{};
    int bank_starts[129]{},bank_ids[192]{};int maps=0,slots=0;
    std::uint64_t epoch=0;bool momentum=false;
    kg::Settings settings;battery::GasModel model;
};
__global__ void run(Fixture* f,int windows) {
    auto grid=cooperative_groups::this_grid();const int tid=blockIdx.x*blockDim.x+threadIdx.x;
    for(int k=0;k<windows;++k) {
        bg::colored_transport(grid,tid,blockDim.x*gridDim.x,4,3,2,f->starts,f->ids,
            f->node_offsets,f->adjacency,f->edges,f->nodes,f->next,f->proposals,f->channels,f->clocks,
            f->settings,f->model,.0001,.0001,f->directions,f->momentum?f->memory:nullptr,
            f->arrivals,f->order,&f->control.mc_saturated_visits,nullptr,&f->control,
            {f->maps,f->slots,26,f->bank_starts,f->bank_ids,&f->epoch});
        for(int i=tid;i<4;i+=blockDim.x*gridDim.x)f->nodes[i]=f->next[i];grid.sync();
    }
}
void launch(Fixture* f,int windows){void* args[]{&f,&windows};check(cudaLaunchCooperativeKernel((void*)run,2,64,args));check(cudaDeviceSynchronize());}
struct Moment { double mass, target; unsigned saturated; };
// Freeze the state between proposals: this isolates the physical clock from
// nonlinear trajectory/splitting errors. Calls the production pair operator.
__global__ void sample_moment(const Fixture* fixture,Moment* out,int draws,double dt) {
    const unsigned index=blockIdx.x*blockDim.x+threadIdx.x;
    kg::Node initial[4]{};
    kg::Settings settings;settings.packet_fraction=.03125;
    battery::GasModel model;model.kawasaki_seed=173+index;
    model.mixing_diffusivity_m2_s=0.;model.mixing_flow_fraction=0.;
    for(int i=0;i<4;++i) {
        initial[i].volume=1e-6;
        initial[i].mass=(4-i)*1e5*initial[i].volume/(settings.R*400.);
        initial[i].energy=initial[i].mass*settings.cv*400.;
    }
    int order[52];gs::draw_maps(order,draws,fixture->maps,9181,index);
    const double exposure=dt*fixture->slots/draws;
    double target=0.,mass=0.;unsigned saturated=0;
    for(int e=0;e<3;++e) {
        kg::Edge edge{e,e+1,2e-8,.7};
        const battery::gas_direction::Arrival empty{};
        const auto link=bg::kawasaki_connection(initial[e],initial[e+1],edge,settings,model,
                                               exposure,nullptr,nullptr,empty,empty);
        target+=link.momentum_flow*dt;
        saturated+=battery::directed_kawasaki::time_saturated(link.s,exposure);
    }
    kg::Clock clocks[3]{};
    for(int k=0;k<draws;++k)
        for(int j=fixture->bank_starts[order[k]];j<fixture->bank_starts[order[k]+1];++j) {
            const int e=fixture->bank_ids[j];kg::Node nodes[4];
            for(int i=0;i<4;++i)nodes[i]=initial[i];
            kg::Edge edge{e,e+1,2e-8,.7};battery::GasChannelState channel{};
            channel.open=true;channel.effective_area_m2=edge.area;bg::Proposal proposal{};
            bg::colored_pair(e,nodes,edge,channel,clocks[e],settings,model,exposure,dt,
                             proposal,nullptr,nullptr,nullptr);
            mass+=channel.transferred_kg;
        }
    out[index]={mass,target,saturated};
}
void mean_flow(Fixture* f) {
    constexpr int count=1<<19;Moment* device;check(cudaMalloc(&device,count*sizeof(Moment)));
    std::vector<Moment> results(count);
    kg::Network topology;topology.initial.resize(4);
    for(int e=0;e<3;++e)topology.edges.push_back({e,e+1});
    for(int partitions:{8,32})for(int draws:{13,26,52}) {
        const auto bank=gs::build_map_bank(topology,partitions,67);
        f->maps=bank.offsets.size()-1;f->slots=bank.slots;
        std::copy(bank.offsets.begin(),bank.offsets.end(),f->bank_starts);
        std::copy(bank.edges.begin(),bank.edges.end(),f->bank_ids);
        sample_moment<<<count/128,128>>>(f,device,draws,.001);
        check(cudaGetLastError());check(cudaMemcpy(results.data(),device,count*sizeof(Moment),cudaMemcpyDeviceToHost));
        double sum=0.,sum2=0.;for(const auto& r:results){sum+=r.mass;sum2+=r.mass*r.mass;
            require(!r.saturated,"Mean flow fixture saturated");}
        const double mean=sum/count,target=results[0].target;
        const double sem=std::sqrt(std::max(0.,sum2/count-mean*mean)/count);
        const double error=std::abs(mean/target-1.);
        std::cout<<"frozen mean flow: partitions="<<partitions<<" draws="<<draws
                 <<" error="<<error<<" relative_sem="<<sem/target<<'\n';
        require(error<.01+6*sem/target,"Map scheduling changed mean physical flux");
    }
    check(cudaFree(device));
}
double field(const kg::Node& n,int f){switch(f){case 0:return n.mass;case 1:return n.energy;case 2:return n.chemical;case 3:return n.oxidizer;case 4:return n.vapor;default:return n.latent;}}
int main(){try {
    Fixture *a,*b;check(cudaMallocManaged(&a,sizeof(Fixture)));check(cudaMallocManaged(&b,sizeof(Fixture)));
    new(a)Fixture{};new(b)Fixture{};
    for(bool blocked:{false,true})for(bool momentum:{false,true}) {
        *a=Fixture{};a->momentum=momentum;a->model.kawasaki_seed=67;
        a->model.mixing_diffusivity_m2_s=0.;a->model.mixing_flow_fraction=0.;
        kg::Network n;
        for(int i=0;i<4;++i) {
            auto& v=a->nodes[i];v.mass=(i?1.:3.)*1e-7;v.energy=v.mass*1000.*(i?300.:650.);v.volume=1e-7;
            v.chemical=i?0.:1.;v.oxidizer=.2*v.mass;v.vapor=.1*v.mass;v.latent=.3*v.mass;n.initial.push_back(v);
        }
        for(int e=0;e<3;++e){a->edges[e]={e,e+1,1e-9,.7};n.edges.push_back(a->edges[e]);
            a->channels[e].open=!(blocked && e==1);a->channels[e].effective_area_m2=a->channels[e].open?1e-9:0.;
            a->directions[e]={1.,0.,0.,.01};}
        const auto bank=gs::build_map_bank(n,32,67);a->maps=bank.offsets.size()-1;a->slots=bank.slots;
        std::copy(bank.offsets.begin(),bank.offsets.end(),a->bank_starts);std::copy(bank.edges.begin(),bank.edges.end(),a->bank_ids);
        const Fixture initial=*a;*b=*a;launch(a,40);launch(b,17);launch(b,23);
        require(a->epoch==40 && b->epoch==40,"Map epoch not per interval");
        for(int f=0;f<6;++f){double before=0.,after=0.;for(int i=0;i<4;++i){before+=field(initial.nodes[i],f);after+=field(a->nodes[i],f);
            require(field(a->nodes[i],f)==field(b->nodes[i],f),"Resume/map RNG changed trajectory");require(field(a->nodes[i],f)>=0.,"Negative inventory");}
            if(f==1 && momentum)for(const auto& m:a->memory)after+=m.kinetic_j;
            require(std::abs(after-before)<1e-12*before,"Statistical ledger failure");}
        for(int e=0;e<3;++e){require(a->clocks[e].batches==b->clocks[e].batches,"Proposal replay mismatch");
            require(a->clocks[e].batches>0,"Missing proposals");
            require(a->channels[e].transferred_kg==b->channels[e].transferred_kg,"Face replay mismatch");}
        if(blocked)require(a->nodes[2].chemical==0. && a->nodes[3].chemical==0. && a->channels[1].transferred_kg==0.,"Barrier leaked");
        *a=initial;launch(a,40);for(int i=0;i<4;++i)require(a->nodes[i].mass==b->nodes[i].mass,"Retry changed RNG");
    }
    mean_flow(a);
    check(cudaFree(a));check(cudaFree(b));std::cout<<"Statistical GPU maps: ledgers, barriers, momentum, retry and split replay passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
