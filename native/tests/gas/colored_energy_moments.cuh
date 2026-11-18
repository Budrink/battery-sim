#pragma once
#include <iomanip>

// Diagnostic only: frozen two-reservoir state, no chemistry, walls, inertia,
// or extra heat/mixing solver. Exercise the actual production pair transition.
struct EnergyProbe {
    double mass, energy, temperature_a, temperature_b;
    dk::Connectivity link;
    double target;
};
__host__ __device__ inline void energy_fixture(kg::Node* n, int test, const kg::Settings& s) {
    for (int k=0;k<2;++k) {
        const double temperature = test==2 ? 400. : (k?320.:400.);
        const double pressure = test==1 ? 1e5 : (k?1e4:3e5);
        n[k]={}; n[k].volume=1e-6;
        n[k].mass=pressure*n[k].volume/(s.R*temperature);
        n[k].energy=n[k].mass*s.cv*temperature;
    }
}
__global__ void energy_samples(EnergyProbe* out, int test, double dt) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    kg::Settings s; s.packet_fraction=.03125;
    kg::Node n[2]; energy_fixture(n,test,s);
    const auto before=n[0];
    kg::Edge edge{};edge.a=0;edge.b=1;edge.area=2e-8;edge.cd=.7;
    battery::GasModel model;model.kawasaki_seed=901+i;
    gd::Arrival arrivals[2]{};
    const auto c=bg::kawasaki_connection(n[0],n[1],edge,s,model,dt,nullptr,nullptr,arrivals[0],arrivals[1]);
    battery::GasChannelState channel{};channel.open=true;channel.effective_area_m2=edge.area;
    kg::Clock clock{};bg::Proposal proposal{};
    bg::colored_pair(0,n,edge,channel,clock,s,model,dt,dt,proposal,nullptr,nullptr,arrivals);
    out[i]={(before.mass-n[0].mass)/dt,(before.energy-n[0].energy)/dt,
            kg::temperature(n[0],s),kg::temperature(n[1],s),c.s,c.momentum_flow};
}
struct EnergyMoment {
    double mass=0.,energy=0.;
};
EnergyMoment integrate_direction(const kg::Node& a,const kg::Node& b,
                                const kg::Settings& s,const dk::Connectivity& c,bool forward,double dt) {
    EnergyMoment r;
    const double fraction=forward?c.fraction_ab:c.fraction_ba;
    constexpr int samples=65536;
    const double event_weight=.5*dk::visit_probability(c,forward,dt)/(dt*samples);
    for(int i=0;i<samples;++i) {
        const double dm=a.mass*fraction*(i+.5)/samples;
        const double de=kg::packet_energy(a,dm,s);
        const auto entropy=kg::parcel_entropy_change(a,b,dm,de,0.,s);
        const double weight=event_weight*std::exp(std::min(0.,entropy.value/(dm*s.R)));
        r.mass+=weight*dm;r.energy+=weight*de;
    }
    return r;
}
void energy_diagnostics() {
    constexpr unsigned count=262144;
    EnergyProbe* device;checked(cudaMalloc(&device,count*sizeof(EnergyProbe)));
    std::vector<EnergyProbe> host(count);
    std::cout<<std::setprecision(12);
    std::cout<<"ENERGY_HEADER,case,dt,target_kg_s,forward_kg_s,reverse_kg_s,forward_W,reverse_W,"
                 "net_W,advective_W,linear_bidirectional_W,mc_W,mc_sem_W,mean_Ta,bulk_Ta,mean_Tb,bulk_Tb,saturated\n";
    for(int test=0;test<3;++test)
    for(double dt:{.005,.00125,.0003125,.00001953125}) {
        energy_samples<<<count/256,256>>>(device,test,dt);checked(cudaGetLastError());
        checked(cudaMemcpy(host.data(),device,count*sizeof(EnergyProbe),cudaMemcpyDeviceToHost));
        kg::Settings s;s.packet_fraction=.03125;kg::Node n[2];energy_fixture(n,test,s);
        const auto& c=host[0].link;
        const auto ab=integrate_direction(n[0],n[1],s,c,true,dt);
        const auto ba=integrate_direction(n[1],n[0],s,c,false,dt);
        double energy=0.,square=0.,mass=0.,ta=0.,tb=0.;
        for(const auto& r:host){energy+=r.energy;square+=r.energy*r.energy;mass+=r.mass;ta+=r.temperature_a;tb+=r.temperature_b;}
        energy/=count;square/=count;mass/=count;ta/=count;tb/=count;
        const double sem=std::sqrt(std::max(0.,square-energy*energy)/(count-1));
        const double cp=s.cv+s.R;
        const double advective=host[0].target*cp*kg::temperature(n[0],s);
        const double linear=cp*(ab.mass*kg::temperature(n[0],s)-ba.mass*kg::temperature(n[1],s));
        const double bulk_a=(n[0].energy-energy*dt)/(s.cv*(n[0].mass-mass*dt));
        const double bulk_b=(n[1].energy+energy*dt)/(s.cv*(n[1].mass+mass*dt));
        std::cout<<"ENERGY,"<<test<<','<<dt<<','<<host[0].target<<','<<ab.mass<<','<<ba.mass
                 <<','<<ab.energy<<','<<ba.energy<<','<<ab.energy-ba.energy<<','<<advective<<','<<linear
                 <<','<<energy<<','<<sem<<','<<ta<<','<<bulk_a<<','<<tb<<','<<bulk_b
                 <<','<<dk::time_saturated(c,dt)<<'\n';
        if(std::abs(energy-(ab.energy-ba.energy))>5*sem+1e-9)
            throw std::runtime_error("Frozen CUDA energy moment differs from dense quadrature");
    }
    checked(cudaFree(device));
}

struct WindowProbe { double raw, mean; };
__global__ void window_samples(WindowProbe* out,double dt,double fraction) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    kg::Settings settings;settings.packet_fraction=fraction;
    kg::Node n[2];energy_fixture(n,0,settings);
    kg::Edge edge{};edge.a=0;edge.b=1;edge.area=2e-10;edge.cd=.7;
    battery::GasModel model;model.kawasaki_seed=2901+i;
    gd::Arrival arrivals[2]{};kg::Clock clock{};
    battery::GasChannelState channel{};channel.open=true;channel.effective_area_m2=edge.area;
    double integral=0.,previous=kg::temperature(n[1],settings);
    const int steps=static_cast<int>(2./dt+.5);
    for(int step=0;step<steps;++step) {
        bg::Proposal proposal{};
        bg::colored_pair(0,n,edge,channel,clock,settings,model,dt,dt,proposal,nullptr,nullptr,arrivals);
        const double current=kg::temperature(n[1],settings);
        if(step>=steps/2)integral+=.5*(previous+current)*dt; // exact [1,2] s window
        previous=current;
    }
    out[i]={previous,integral};
}
double choked_receiver_temperature(double time) {
    // Independent one-way finite-reservoir solution. Aperture slowed 100x so
    // a full physical one-second window fits inside the choked regime.
    constexpr double cv=1000.,R=287.,gamma=1.287;
    const double ma=3e5*1e-6/(R*400.),mb=1e4*1e-6/(R*320.);
    const double q0=.7*2e-10*3e5*std::sqrt(gamma/(R*400.)*
                     std::pow(2./(gamma+1.),(gamma+1.)/(gamma-1.)));
    const double x=std::pow(1.+(gamma-1.)*q0*time/(2.*ma),-2./(gamma-1.));
    return (mb*cv*320.+ma*cv*400.*(1.-std::pow(x,gamma)))/(cv*(mb+ma*(1.-x)));
}
void window_diagnostics() {
    constexpr unsigned count=16384;
    WindowProbe* device;checked(cudaMalloc(&device,count*sizeof(WindowProbe)));
    std::vector<WindowProbe> host(count);
    double reference=0.;constexpr int quadrature=65536;
    for(int i=0;i<quadrature;++i)reference+=choked_receiver_temperature(1.+(i+.5)/quadrature)/quadrature;
    std::cout<<std::setprecision(12)<<"WINDOW_HEADER,fraction,dt,exact_raw,raw_mean,raw_sd,raw_sem,exact_1s,mean_1s,sd_1s,sem_1s\n";
    for(double fraction:{.03125,.001953125})for(double dt:{.02,.005}) {
        window_samples<<<count/256,256>>>(device,dt,fraction);checked(cudaGetLastError());
        checked(cudaMemcpy(host.data(),device,count*sizeof(WindowProbe),cudaMemcpyDeviceToHost));
        double raw=0.,raw2=0.,mean=0.,mean2=0.;
        for(const auto& r:host){raw+=r.raw;raw2+=r.raw*r.raw;mean+=r.mean;mean2+=r.mean*r.mean;}
        raw/=count;mean/=count;
        const double sd_raw=std::sqrt(std::max(0.,(raw2-count*raw*raw)/(count-1)));
        const double sd_mean=std::sqrt(std::max(0.,(mean2-count*mean*mean)/(count-1)));
        std::cout<<"WINDOW,"<<fraction<<','<<dt<<','<<choked_receiver_temperature(2.)<<','<<raw<<','<<sd_raw
                 <<','<<sd_raw/std::sqrt(count)<<','<<reference<<','<<mean<<','<<sd_mean
                 <<','<<sd_mean/std::sqrt(count)<<'\n';
    }
    checked(cudaFree(device));
}
