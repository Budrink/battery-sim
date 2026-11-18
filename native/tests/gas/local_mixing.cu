#include "../../core/src/gas/transport/batched_gas.cuh"
#include <array>
#include <iostream>
#include <stdexcept>
namespace bg = battery::batched_gas;
namespace kg = battery::kawasaki;
using namespace battery;
void check(cudaError_t code) { if(code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code)); }
void require(bool ok, const char* message) { if(!ok) throw std::runtime_error(message); }
struct Fixture {
    kg::Node gas[2]; ThermalState solid[2]; GasThermalPatch patches[4];
    double capacity[2]{3.,4.}, heat[4]{}, conductance[4]{}, coefficients[3]{};
    int go[3]{0,3,4}, gi[4]{0,1,2,3}, so[3]{0,2,4}, si[4]{0,1,2,3};
    int stars[3]{0,2,3}, solids[3]{0,1,1}, po[4]{0,2,3,4}, pi[4]{0,1,2,3};
    int colors[3]{0,1,2}, ids[2]{0,1};
    bg::MixSolveState work[2]{}; bg::Control control{}; int error=0;
};
__global__ void evolve(Fixture* f, double duration, int steps) {
    const auto grid = cooperative_groups::this_grid();
    __shared__ double shared[256];
    kg::Settings settings;
    GasModel model; model.joint_gas_surface_mixing=true;
    GasFilmView films{f->patches,f->go,f->gi,f->solid,f->capacity,f->heat,f->conductance,f->so,f->si,2};
    films.stars={f->stars,f->solids,f->po,f->pi,f->colors,f->ids,f->coefficients,2};
    for(int step=0;step<steps;++step)
        bg::colored_mix_snapshot(grid,threadIdx.x,blockDim.x,f->gas,
            settings,model,duration/steps,f->work,&f->control,shared,&f->error,films);
}
__global__ void pair_diffusion(kg::Node* nodes, double duration, int steps) {
    kg::Settings settings;
    settings.mixing_connectivity.background_conductance_w_per_k=1.;
    settings.mixing_connectivity.active_conductance_w_per_k=0.;
    GasModel model; model.mixing_diffusivity_m2_s=.01;
    kg::Edge edge{0,1,.01,.7,.01};
    GasChannelState channel{};
    for(int k=0;k<steps;++k)
        bg::local_pair_mixing(nodes[0],nodes[1],edge,channel,settings,model,duration/steps,0.);
}
void pair_analytic() {
    kg::Settings settings;
    settings.mixing_connectivity.background_conductance_w_per_k=1.;
    settings.mixing_connectivity.active_conductance_w_per_k=0.;
    kg::Node input[2]{{.001,0.,.001,.1,2.,.0002},{.003,0.,.001,.2,4.,.0003}};
    input[0].energy=(settings.cv*.001+.1)*600.;input[1].energy=(settings.cv*.003+.2)*300.;
    input[0].vapor=.0001;input[1].vapor=.0006;input[0].latent=1.;input[1].latent=2.;
    const kg::Edge edge{0,1,.01,.7,.01}; const double duration=.2;
    const double g=mixing_conductance(input[0],input[1],edge,settings,.01,0.,0.);
    const double ca=settings.cv*input[0].mass+input[0].solid_capacity;
    const double cb=settings.cv*input[1].mass+input[1].solid_capacity;
    const double eq=(input[0].energy+input[1].energy)/(ca+cb);
    const double expected=eq+(600.-eq)*std::exp(-settings.cv*g*(1./ca+1./cb)*duration);
    const double ceq=(input[0].chemical+input[1].chemical)/(input[0].mass+input[1].mass);
    const double chemical=input[0].mass*(ceq+(input[0].chemical/input[0].mass-ceq)*
        std::exp(-g*(1./input[0].mass+1./input[1].mass)*duration));
    kg::Node* device;check(cudaMalloc(&device,sizeof(input)));
    for(int steps:{1,4,32}) {
        check(cudaMemcpy(device,input,sizeof(input),cudaMemcpyHostToDevice));
        pair_diffusion<<<1,1>>>(device,duration,steps);
        kg::Node out[2];check(cudaMemcpy(out,device,sizeof(out),cudaMemcpyDeviceToHost));
        require(std::abs(kg::temperature(out[0],settings)-expected)<1e-9,"Local pair heat differs from analytical exponential");
        require(std::abs(out[0].chemical-chemical)<1e-12,"Local pair species differ from analytical exponential");
        require(out[0].mass==input[0].mass && out[1].mass==input[1].mass,"Counterexchange changes net mass");
        require(std::abs(out[0].energy+out[1].energy-input[0].energy-input[1].energy)<1e-10,"Local pair energy balance");
        require(std::abs(out[0].vapor+out[1].vapor-input[0].vapor-input[1].vapor)<1e-14,"Local pair vapor balance");
        require(std::abs(out[0].oxidizer+out[1].oxidizer-input[0].oxidizer-input[1].oxidizer)<1e-14,"Local pair oxygen balance");
        require(std::abs(out[0].latent+out[1].latent-input[0].latent-input[1].latent)<1e-12,"Local pair latent heat balance");
    }
    check(cudaFree(device));
    std::cout<<"fused pair mixing: analytical heat/species exponential and all ledgers passed\n";
}
using State=std::array<double,4>;
State derivative(State t) {
    const double q0=.4*(t[0]-t[2]), q1=.7*(t[0]-t[3]), q2=.6*(t[1]-t[3]);
    return {-(q0+q1)/.02,-q2/.03,q0/3.,(q1+q2)/4.};
}
State reference(double duration) {
    State t{700.,400.,300.,350.};
    constexpr int steps=20000; const double h=duration/steps;
    for(int n=0;n<steps;++n) {
        const auto a=derivative(t);
        State v; for(int i=0;i<4;++i)v[i]=t[i]+h*a[i]/2.;
        const auto b=derivative(v);
        for(int i=0;i<4;++i)v[i]=t[i]+h*b[i]/2.;
        const auto c=derivative(v);
        for(int i=0;i<4;++i)v[i]=t[i]+h*c[i];
        const auto d=derivative(v);
        for(int i=0;i<4;++i)t[i]+=h*(a[i]+2*b[i]+2*c[i]+d[i])/6.;
    }
    return t;
}
int main() { try {
    pair_analytic();
    Fixture input{}; kg::Settings settings;
    for(int i=0;i<2;++i) {
        input.gas[i].mass=(i?.03:.02)/settings.cv;
        input.gas[i].energy=(i?.03:.02)*(i?400.:700.);
        input.gas[i].volume=1e-5;
        input.solid[i].temperature_k=i?350.:300.;
    }
    const double g[]{.1,.3,.7,.6};
    for(int i=0;i<4;++i) {
        auto& p=input.patches[i];p.compartment=i==3?1:0;p.volume=i<2?0:1;
        p.law.background_conductance_w_per_k=g[i];p.law.active_conductance_w_per_k=0.;
    }
    Fixture* device;check(cudaMalloc(&device,sizeof(Fixture)));
    const double duration=.1; const auto exact=reference(duration);
    double previous=1e300;
    for(int steps:{1,4,16,64,256}) {
        check(cudaMemcpy(device,&input,sizeof(input),cudaMemcpyHostToDevice));
        double time=duration; void* args[]{&device,&time,&steps};
        check(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(evolve),1,64,args));
        Fixture result;check(cudaMemcpy(&result,device,sizeof(result),cudaMemcpyDeviceToHost));
        require(result.error==0,"Local star kernel failed");
        const State actual{kg::temperature(result.gas[0],settings),kg::temperature(result.gas[1],settings),
            300.+(result.heat[0]+result.heat[1])/3.,350.+(result.heat[2]+result.heat[3])/4.};
        double error=0., energy=result.gas[0].energy+result.gas[1].energy;
        for(double q:result.heat) energy+=q;
        require(std::abs(energy-input.gas[0].energy-input.gas[1].energy)<1e-10,"Star heat ledger failed");
        for(int i=0;i<4;++i) {
            require(actual[i]>=300.-1e-10 && actual[i]<=700.+1e-10,"Star maximum principle failed");
            error=std::max(error,std::abs(actual[i]-exact[i]));
        }
        require(error<previous,"Shared finite-wall refinement does not converge");previous=error;
        if(steps==256)require(error<.1,"Local star differs from independent ODE by more than 0.1 K");
        std::cout<<"shared-wall/duplicate-contact steps="<<steps<<" max_error_K="<<error<<'\n';
    }
    check(cudaFree(device));
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;} }
