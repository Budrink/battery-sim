#include "../../core/src/gas/transport/colored_kawasaki.cuh"
#include <iostream>
#include <stdexcept>
#include <vector>

namespace kg = battery::kawasaki;
namespace bg = battery::batched_gas;
using namespace battery;

struct Result { double error, mixed, expected_mixed, residual; unsigned accepted; };

// The same accepted MC parcel is followed by entrainment driven by the
// constitutive MEAN face flux. Thermal random crossings must not drive a
// second mechanical mixing term. Molecular/thermal diffusion is off here.
__global__ void check_visits(Result* results, int count, int pressure_case) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    kg::Settings settings;
    GasModel model;
    model.mixing_diffusivity_m2_s = 0.;
    model.mixing_flow_fraction = .72;
    model.thermal_stirring_coefficient = 0.;
    kg::Node initial[2]{};
    for (int j=0;j<2;++j) {
        auto& n=initial[j]; n.mass=1e-6; n.volume=1e-6; n.solid_capacity=.001;
        const double t = pressure_case == 0 ? 400. : ((j == 0) == (pressure_case == 1) ? 600. : 300.);
        n.energy=(n.solid_capacity+settings.cv*n.mass)*t;
        n.chemical=j ? .02 : .2; n.oxidizer=n.mass*(j ? .2 : .01);
        n.vapor=n.mass*(j ? .1 : .3); n.latent=j ? .01 : .03;
    }
    kg::Node actual[2]{initial[0],initial[1]}, reference[2]{initial[0],initial[1]};
    kg::Edge edge{0,1,1e-7,.7,.001};
    GasChannelState channel{}, reference_channel{};
    channel.open=reference_channel.open=true;
    channel.effective_area_m2=reference_channel.effective_area_m2=edge.area;
    kg::Clock clock{}, reference_clock{};
    bg::Proposal proposal{}, reference_proposal{};
    constexpr double dt=.02;
    gas_direction::Arrival empty{};
    const auto link=bg::kawasaki_connection(initial[0],initial[1],edge,settings,model,dt,
                                           nullptr,nullptr,empty,empty);
    bg::colored_pair(i,actual,edge,channel,clock,settings,model,dt,dt,proposal,nullptr,nullptr,nullptr);
    auto no_entrainment=model; no_entrainment.mixing_flow_fraction=0.;
    bg::colored_pair(i,reference,edge,reference_channel,reference_clock,settings,no_entrainment,
                     dt,dt,reference_proposal,nullptr,nullptr,nullptr);
    const double represented_flow=link.momentum_flow * fmin(1.,1./(link.s.attempt_rate*dt));
    bg::local_pair_mixing(reference[0],reference[1],edge,reference_channel,settings,model,dt,represented_flow);
    double error=0.;
    for(int j=0;j<2;++j) {
        error=fmax(error,fabs(actual[j].energy-reference[j].energy));
        error=fmax(error,fabs(actual[j].chemical-reference[j].chemical));
        error=fmax(error,fabs(actual[j].oxidizer-reference[j].oxidizer)*1e6);
        error=fmax(error,fabs(actual[j].vapor-reference[j].vapor)*1e6);
        error=fmax(error,fabs(actual[j].latent-reference[j].latent));
    }
    const double residual=fabs(actual[0].energy+actual[1].energy-initial[0].energy-initial[1].energy);
    results[i]={error,channel.mixed_mass_kg,reference_channel.mixed_mass_kg,residual,
                static_cast<unsigned>(clock.events)};
}
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
int main(){try{
    directed_kawasaki::Connectivity clock;clock.attempt_rate=10.;
    if(directed_kawasaki::represented_mean_flow(clock,.01,3.)!=3. ||
       directed_kawasaki::represented_mean_flow(clock,.2,-3.)!=-1.5 ||
       directed_kawasaki::represented_mean_flow(clock,.2,0.)!=0.)
        throw std::runtime_error("Represented first moment does not match the visit clock");
    constexpr int count=512;
    Result* device;check(cudaMalloc(&device,count*sizeof(Result)));
    std::vector<Result> values(count);
    bool passed=true;
    for(int c=0;c<3;++c){
        check_visits<<<count/128,128>>>(device,count,c);
        check(cudaMemcpy(values.data(),device,count*sizeof(Result),cudaMemcpyDeviceToHost));
        double error=0.,mixed=0.,expected=0.,residual=0.;unsigned accepted=0;
        for(const auto&r:values){error=std::max(error,r.error);mixed+=r.mixed;expected+=r.expected_mixed;residual=std::max(residual,r.residual);accepted+=r.accepted;}
        std::cout<<"case="<<c<<" accepted="<<accepted<<" max_error="<<error
                 <<" mixed="<<mixed<<" expected="<<expected<<" energy_residual="<<residual<<'\n';
        passed &= accepted>0 && error<1e-12 && residual<1e-12;
        if(c==0)passed &= mixed==0.;
        else passed &= mixed>0.;
    }
    check(cudaFree(device));
    if(!passed)throw std::runtime_error("MC entrainment is not driven by the mean pressure flux");
    std::cout<<"Mean-flux entrainment: equilibrium, both directions and conservation passed\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
