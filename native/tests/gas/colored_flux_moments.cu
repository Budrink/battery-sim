#include "../../core/src/gas/transport/colored_kawasaki.cuh"
#include <iostream>
#include <stdexcept>
#include <vector>
namespace kg = battery::kawasaki;
namespace bg = battery::batched_gas;
namespace gd = battery::gas_direction;
namespace dk = battery::directed_kawasaki;
struct Result { double mass, mass2, target, scale, time_load; unsigned errors; };
__global__ void sample(Result* results, int test, double dt) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    kg::Settings s; s.packet_fraction=.03125;
    kg::Node n[2]{};
    for(int k=0;k<2;++k) {
        n[k].volume=1e-6;
        const double p=test==2?1e5:(k?1e5:3e5);
        n[k].mass=p*n[k].volume/(s.R*400.);
        n[k].energy=n[k].mass*s.cv*400.;
        n[k].chemical=n[k].mass*1e6; n[k].oxidizer=.2*n[k].mass;
        n[k].vapor=.1*n[k].mass; n[k].latent=n[k].mass*2e4;
    }
    if(test==3) { auto tmp=n[0];n[0]=n[1];n[1]=tmp; }
    if(test==4) {n[1].volume*=10.;n[1].mass*=10.;n[1].energy*=10.;}
    kg::Edge e{};e.a=0;e.b=1;e.area=2e-8;e.cd=.7;
    gd::Direction direction{1.,0.,0.,.01};gd::Memory memory{};gd::Arrival arrival[2]{};
    battery::GasModel model;model.kawasaki_seed=173+i;model.dynamic_viscosity_pa_s=2e-5;
    if(test==5) { // Coasting AGAINST the current pressure gradient has support.
        memory.flow_kg_s=-4e-5;
        memory.kinetic_j=gd::kinetic_energy(memory.flow_kg_s,.01,e.area,
                            .5*(n[0].mass/n[0].volume+n[1].mass/n[1].volume));
    }
    const bool inertia=test!=0;
    auto* m=inertia?&memory:nullptr;
    auto link=bg::kawasaki_connection(n[0],n[1],e,s,model,dt,&direction,m,arrival[0],arrival[1]);
    const auto constants=kg::flow_constants(s);
    const auto cached=bg::kawasaki_connection(n[0],n[1],e,s,model,dt,&direction,m,
        arrival[0],arrival[1],&constants);
    const auto before_a=n[0],before_b=n[1];const double kinetic=memory.kinetic_j;
    battery::GasChannelState ch{};ch.open=true;ch.effective_area_m2=e.area;
    kg::Clock clock{};bg::Proposal proposal{};
    bg::colored_pair(0,n,e,ch,clock,s,model,dt,dt,proposal,&direction,m,arrival);
    const auto equal=[](double a,double b){return fabs(a-b)<1e-11*fmax(1e-12,fmax(fabs(a),fabs(b)));};
    unsigned errors=!equal(n[0].mass+n[1].mass,before_a.mass+before_b.mass) ||
        !equal(n[0].energy+n[1].energy+memory.kinetic_j,before_a.energy+before_b.energy+kinetic) ||
        !equal(n[0].chemical+n[1].chemical,before_a.chemical+before_b.chemical) ||
        !equal(n[0].oxidizer+n[1].oxidizer,before_a.oxidizer+before_b.oxidizer) ||
        !equal(n[0].vapor+n[1].vapor,before_a.vapor+before_b.vapor) ||
        !equal(n[0].latent+n[1].latent,before_a.latent+before_b.latent) ||
        clock.batches!=1 || clock.events>1;
    if(dk::time_saturated(link.s,dt)) errors|=2;
    if(!equal(cached.momentum_flow,link.momentum_flow) || !equal(cached.s.ab,link.s.ab) ||
       !equal(cached.s.ba,link.s.ba))errors|=8;
    const double thermal_ab=bg::thermal_escape_intensity(before_a,e,s,0.);
    const double thermal_ba=bg::thermal_escape_intensity(before_b,e,s,0.);
    if(!equal(link.s.ab*link.s.ba,thermal_ab*thermal_ba))errors|=4;
    const double q=ch.transferred_kg/dt;
    results[i]={q,q*q,link.momentum_flow,
        link.s.ab*before_a.mass+link.s.ba*before_b.mass,link.s.attempt_rate*dt,errors};
}
void checked(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
__host__ __device__ double probability_error(unsigned i, bool transport = false) {
    kg::Settings s;
    const auto u=[&](int j){return kg::uniform(713,i,0,j);};
    // Include material changes, not just the default ideal-gas constants.
    s.cv=500.+1500.*u(7);s.R=100.+400.*u(8);
    kg::Node a{},b{};a.mass=1e-5;b.mass=a.mass*exp(8*(u(0)-.5));
    a.volume=1e-5;b.volume=a.volume*exp(4*(u(1)-.5));
    if(i%3==0)a.solid_capacity=s.cv*a.mass*100*u(2);
    if(i%5==0)b.solid_capacity=s.cv*b.mass*100*u(3);
    a.energy=(s.cv*a.mass+a.solid_capacity)*(250+2250*u(4));
    b.energy=(s.cv*b.mass+b.solid_capacity)*(250+2250*u(5));
    const double f=transport && i%7==0 ? 1. : (i%2?u(6):exp(-20*u(6)));
    const double ref=kg::accepted_mass_weight_reference(a,b,s,f);
    const double fast=transport ? kg::transport_mass_weight(a,b,s,f,kg::mass_weight_coefficients(a,b,s))
                                : kg::accepted_mass_weight(a,b,s,f);
    return transport ? fabs(fast-ref) : fabs(fast-ref)/ref;
}
__host__ __device__ double reverse_cache_error(unsigned i) {
    kg::Settings s; s.cv=500.+1500.*kg::uniform(887,i,0,0);
    s.R=100.+400.*kg::uniform(887,i,0,1);
    kg::Node a{},b{};
    a.mass=1e-8;b.mass=a.mass*exp(20.*(kg::uniform(887,i,0,2)-.5));
    a.volume=1e-6;b.volume=a.volume*exp(12.*(kg::uniform(887,i,0,3)-.5));
    if(i%2)a.solid_capacity=.01;
    if(i%3)b.solid_capacity=.02;
    a.energy=(s.cv*a.mass+a.solid_capacity)*(250.+2000.*kg::uniform(887,i,0,4));
    b.energy=(s.cv*b.mass+b.solid_capacity)*(250.+2000.*kg::uniform(887,i,0,5));
    const double f=.001+.998*kg::uniform(887,i,0,6);
    const auto forward=kg::mass_weight_coefficients(a,b,s);
    const auto cached=kg::reverse_mass_weight_coefficients(a,b,s,forward);
    const auto reference=kg::mass_weight_coefficients(b,a,s);
    const double exact=kg::transport_mass_weight(b,a,s,f,reference);
    const double fast=kg::transport_mass_weight(b,a,s,f,cached);
    return fabs(exact-fast)/fmax(1e-20,exact);
}
__global__ void probability_errors(double* out, unsigned count, bool transport = false, bool reverse = false) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count)out[i]=reverse?reverse_cache_error(i):probability_error(i,transport);
}
void quadrature() {
    kg::Settings s;
    double worst=0.;
    for(double ratio:{.01,.1,.5,1.,3.,10.,100.})
    for(double temperature:{.1,.5,1.,2.,10.})
    for(double f:{.001,.03125,.2,.8,1.})
    for(double capacity:{0.,.01}) {
        kg::Node a{},b{};a.mass=1e-6;b.mass=ratio*1e-6;a.volume=b.volume=1e-6;
        a.solid_capacity=b.solid_capacity=capacity;
        a.energy=(s.cv*a.mass+capacity)*400.;b.energy=(s.cv*b.mass+capacity)*400.*temperature;
        double reference=0.;constexpr int samples=4096;
        for(int k=0;k<samples;++k){
            const double x=(k+.5)/samples,dm=a.mass*f*x;
            const auto ds=kg::parcel_entropy_change(a,b,dm,kg::packet_energy(a,dm,s),0.,s);
            reference+=2.*x*std::exp(std::min(0.,ds.value/(dm*s.R)))/samples;
        }
        const double value=kg::accepted_mass_weight(a,b,s,f);
        worst=std::max(worst,std::abs(value-reference));
        if(!std::isfinite(value)||std::abs(value-reference)>.005)
            throw std::runtime_error("Accepted-mass quadrature exceeds 0.5 percentage point absolute error");
    }
    std::cout<<"accepted mass weight: worst absolute quadrature error="<<worst<<'\n';
    double fast_error=0.;
    for(unsigned i=0;i<100000;++i){
        const double error=probability_error(i);
        fast_error=std::max(fast_error,error);
        if(!std::isfinite(error)||error>1e-4)
            throw std::runtime_error("Mixed-precision probability exceeds 0.01% reference error");
    }
    std::cout<<"mixed-precision probability: worst relative error="<<fast_error<<'\n';
    // Device intrinsics are deliberately different from the host fallback.
    // Compare on the GPU as well, not just a CPU emulation of the polynomial.
    constexpr unsigned count=100000;
    double* device;checked(cudaMalloc(&device,count*sizeof(double)));
    probability_errors<<<(count+255)/256,256>>>(device,count);
    checked(cudaGetLastError());
    std::vector<double> errors(count);
    checked(cudaMemcpy(errors.data(),device,count*sizeof(double),cudaMemcpyDeviceToHost));
    double device_error=0.;
    for(double error:errors) {
        device_error=std::max(device_error,error);
        if(!std::isfinite(error)||error>1e-4)
            throw std::runtime_error("Device probability approximation exceeds 0.01% reference error");
    }
    std::cout<<"device probability: worst relative error="<<device_error<<'\n';
    probability_errors<<<(count+255)/256,256>>>(device,count,true);
    checked(cudaMemcpy(errors.data(),device,count*sizeof(double),cudaMemcpyDeviceToHost));
    double production_error=0.;
    for(unsigned i=0;i<count;++i) {
        const double error=std::max(errors[i],probability_error(i,true));
        production_error=std::max(production_error,error);
        if(!std::isfinite(error)||error>1e-4)
            throw std::runtime_error("Adaptive transport quadrature exceeds 0.0001 absolute weight error");
    }
    std::cout<<"adaptive transport probability: worst absolute error="<<production_error<<'\n';
    probability_errors<<<(count+255)/256,256>>>(device,count,false,true);
    checked(cudaMemcpy(errors.data(),device,count*sizeof(double),cudaMemcpyDeviceToHost));
    checked(cudaFree(device));
    double cache_error=0.;
    for(unsigned i=0;i<count;++i) {
        const double error=std::max(errors[i],reverse_cache_error(i));
        cache_error=std::max(cache_error,error);
        if(!std::isfinite(error)||error>1e-5)
            throw std::runtime_error("Reverse-coefficient cache changed the accepted first moment");
    }
    std::cout<<"reverse coefficient cache: worst relative error="<<cache_error<<'\n';
}
#include "colored_energy_moments.cuh"
#include "colored_convergence.cuh"
int main(int argc,char** argv){try{
    if(argc>=2 && std::string(argv[1])=="--convergence") {
        convergence::run(argc==3?std::stod(argv[2]):battery::GasModel{}.kawasaki_packet_fraction);return 0;
    }
    if(argc>=2 && std::string(argv[1])=="--convergence-fast") {
        convergence::run(argc==3?std::stod(argv[2]):battery::GasModel{}.kawasaki_packet_fraction,true);return 0;
    }
    if(argc==2 && std::string(argv[1])=="--energy") {energy_diagnostics();return 0;}
    if(argc==2 && std::string(argv[1])=="--window") {window_diagnostics();return 0;}
    quadrature();
    constexpr unsigned count=262144;
    Result* device;checked(cudaMalloc(&device,count*sizeof(Result)));std::vector<Result> host(count);
    for(double dt:{.001,.0000625})for(int test=0;test<6;++test){
        sample<<<count/256,256>>>(device,test,dt);checked(cudaGetLastError());
        checked(cudaMemcpy(host.data(),device,count*sizeof(Result),cudaMemcpyDeviceToHost));
        double mean=0.,square=0.;unsigned errors=0;
        for(const auto& r:host){mean+=r.mass;square+=r.mass2;errors+=r.errors;}
        mean/=count;square/=count;const double sem=std::sqrt(std::max(0.,square-mean*mean)/(count-1));
        std::cout<<"case="<<test<<" dt="<<dt<<" target="<<host[0].target
                 <<" mean="<<mean<<" SEM="<<sem<<" nu_dt="<<host[0].time_load
                 <<" ledger/errors="<<errors<<'\n';
        if(errors||!std::isfinite(mean)||std::abs(mean-host[0].target)>
                5.*sem+.001*host[0].scale)
            throw std::runtime_error("MC accepted first moment differs from mechanical flow");
    }
    checked(cudaFree(device));
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
