#include "../../core/src/gas/transport/colored_kawasaki.cuh"
#include <iostream>
#include <stdexcept>
#include <new>
namespace bg=battery::batched_gas;
namespace kg=battery::kawasaki;
namespace gd=battery::gas_direction;
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
void require(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
struct Fixture {
    kg::Node nodes[4],next[4]; kg::Edge edges[3]; kg::Clock clocks[3]{};
    battery::GasChannelState channels[3]{}; bg::Proposal proposals[3]{};
    gd::Direction directions[3]{};gd::Memory memory[3]{};gd::Arrival arrivals[4]{};
    int offsets[5]{0,1,3,5,6},incidence[6]{0,0,1,1,2,2};
    int starts[3]{0,2,3},ids[3]{0,2,1},order[2]{};
    int active[2]{1,1};
    kg::Settings settings; battery::GasModel model; bg::Control control;
    bool momentum=false;double dt=.2,duration=.2;
};
__global__ void advance(Fixture* f) {
    const auto grid=cooperative_groups::this_grid();
    const int tid=blockIdx.x*blockDim.x+threadIdx.x,stride=blockDim.x*gridDim.x;
    bg::colored_transport(grid,tid,stride,4,3,2,f->starts,f->ids,
        f->offsets,f->incidence,f->edges,f->nodes,f->next,f->proposals,f->channels,f->clocks,
        f->settings,f->model,f->dt,f->duration,f->directions,f->momentum?f->memory:nullptr,
        f->arrivals,f->order,&f->control.mc_saturated_visits,f->active,&f->control);
    for(int i=tid;i<4;i+=stride)f->nodes[i]=f->next[i];
}
__global__ void mix_once(Fixture* f) {
    const auto grid=cooperative_groups::this_grid();
    const int tid=blockIdx.x*blockDim.x+threadIdx.x,stride=blockDim.x*gridDim.x;
    for(int k=0;k<2;++k) {
        const int color=f->order[k];
        for(int j=f->starts[color]+tid;j<f->starts[color+1];j+=stride) {
            const int e=f->ids[j];auto edge=f->edges[e];
            edge.area=f->channels[e].open?f->channels[e].effective_area_m2:0.;
            if(edge.area>0.)bg::local_pair_mixing(f->nodes[edge.a],f->nodes[edge.b],edge,
                f->channels[e],f->settings,f->model,f->duration,0.);
        }
        grid.sync();
    }
}
void launch(Fixture* f,bool mixing=false) {
    void* args[]{&f};
    check(cudaLaunchCooperativeKernel(mixing?(void*)mix_once:(void*)advance,2,64,args));
    check(cudaDeviceSynchronize());
}
void initialize(Fixture& f,int budget,bool momentum,bool mixing,bool closed) {
    f=Fixture{};f.model.kawasaki_seed=731;f.model.kawasaki_max_transport_sweeps=budget;
    f.active[1]=closed?0:1;
    f.model.dynamic_viscosity_pa_s=1.8e-5;f.momentum=momentum;
    f.model.mixing_diffusivity_m2_s=mixing?1e-5:0.;f.model.mixing_flow_fraction=0.;
    for(int i=0;i<4;++i) {
        auto& n=f.nodes[i];n.mass=(i==0?3.:1.)*1e-7;n.volume=1e-7;
        n.energy=f.settings.cv*n.mass*(i==0?650.:300.);
        n.chemical=i==0?1.:0.;n.oxidizer=.2*n.mass;n.vapor=.1*n.mass;n.latent=.3*n.mass;
    }
    for(int e=0;e<3;++e) {
        auto& edge=f.edges[e];edge.a=e;edge.b=e+1;edge.area=1e-6;edge.cd=.7;
        f.channels[e].open=!(closed && e==1);f.channels[e].effective_area_m2=f.channels[e].open?edge.area:0.;
        f.directions[e]={1.,0.,0.,.01};
    }
}
double field(const kg::Node& n,int f) {
    switch(f){case 0:return n.mass;case 1:return n.energy;case 2:return n.chemical;
        case 3:return n.oxidizer;case 4:return n.vapor;default:return n.latent;}
}
int main(){try {
    using battery::gas_sampling::requested_sweeps;
    require(requested_sweeps(0.,.2)==1 && requested_sweeps(5.,.2)==1,"Unit clock budget");
    require(requested_sweeps(5.1,.2)==2 && requested_sweeps(INFINITY,.2)==UINT_MAX,"Large clock budget");
    Fixture *actual,*reference;check(cudaMallocManaged(&actual,sizeof(Fixture)));
    check(cudaMallocManaged(&reference,sizeof(Fixture)));new(actual)Fixture{};new(reference)Fixture{};
    double worst=0.;int cases=0;
    for(int cap:{1,8,32})for(bool momentum:{false,true})for(bool mixing:{false,true})for(bool closed:{false,true}) {
        initialize(*actual,cap,momentum,mixing,closed);const auto initial=*actual;
        *reference=initial;launch(actual);const unsigned n=actual->control.mc_transport_sweeps;
        require(n>=1 && n<=unsigned(cap),"Unbounded transport work");
        reference->model.kawasaki_max_transport_sweeps=1;reference->dt=initial.dt/n;
        if(n>1)reference->model.mixing_diffusivity_m2_s=0.;
        for(unsigned k=0;k<n;++k)launch(reference);
        if(n>1 && mixing){reference->model.mixing_diffusivity_m2_s=initial.model.mixing_diffusivity_m2_s;launch(reference,true);}
        for(int f=0;f<6;++f) {
            double before=0.,after=0.;
            for(int i=0;i<4;++i) {
                before+=field(initial.nodes[i],f);after+=field(actual->nodes[i],f);
                const double scale=fmax(1e-30,fabs(field(reference->nodes[i],f)));
                worst=fmax(worst,fabs(field(actual->nodes[i],f)-field(reference->nodes[i],f))/scale);
                require(field(actual->nodes[i],f)>=0.,"Negative inventory");
            }
            if(f==1 && momentum)for(const auto& m:actual->memory)after+=m.kinetic_j;
            require(fabs(after-before)<1e-12*before,"Global material/thermal/kinetic ledger");
        }
        for(int e=0;e<3;++e) {
            require(actual->clocks[e].batches==n,"Not one visit per internal sweep");
            require(actual->clocks[e].events==reference->clocks[e].events,"RNG sequence changed");
            require(fabs(actual->channels[e].transferred_kg-reference->channels[e].transferred_kg)<1e-19,"Channel mass integral");
            require(fabs(actual->channels[e].mass_flow_kg_s*initial.dt-actual->channels[e].transferred_kg)<1e-19,"Channel flow not averaged over whole interval");
            require(fabs(actual->channels[e].mixed_mass_kg-reference->channels[e].mixed_mass_kg)<1e-19,"Mixing repeated or changed");
            if(momentum) {
                require(fabs(actual->memory[e].face_flow_kg_s*initial.dt-actual->channels[e].transferred_kg)<1e-19,"Memory is not whole-window face flow");
                require(fabs(actual->memory[e].flow_kg_s-reference->memory[e].flow_kg_s)<1e-19,"Mechanical state differs from refined transport");
            }
        }
        if(closed)require(actual->nodes[2].chemical==0. && actual->nodes[3].chemical==0.,"Closed barrier leak");
        ++cases;
    }
    require(worst<1e-12,"Bounded GPU loop differs from explicit transport-only replay");
    check(cudaFree(actual));check(cudaFree(reference));
    std::cout<<cases<<" bounded sweep cases; max replay relative error="<<worst<<"\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
