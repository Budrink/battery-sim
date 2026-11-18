#include "../../core/src/gas/transport/colored_kawasaki.cuh"
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace bg = battery::batched_gas;
namespace kg = battery::kawasaki;
void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
template<class T> T* upload(const std::vector<T>& values) {
    T* out; check(cudaMalloc(&out,values.size()*sizeof(T)));
    check(cudaMemcpy(out,values.data(),values.size()*sizeof(T),cudaMemcpyHostToDevice)); return out;
}
__global__ void run(kg::Node* nodes, kg::Node* next, const kg::Edge* edges,
                    battery::GasChannelState* channels, kg::Clock* clocks,
                    bg::Proposal* proposals, const int* starts, const int* ids,
                    int* order, const int* active) {
    const auto grid=cooperative_groups::this_grid();
    kg::Settings settings; battery::GasModel model; model.kawasaki_seed=91;
    for(int k=0;k<12;++k) {
        bg::colored_transport(grid,blockIdx.x*blockDim.x+threadIdx.x,blockDim.x*gridDim.x,
                              4,24,24,starts,ids,nullptr,nullptr,edges,nodes,next,proposals,
                              channels,clocks,settings,model,.001,.001,nullptr,nullptr,nullptr,
                              order,nullptr,active);
        auto* temp=nodes;nodes=next;next=temp;
    }
}
__global__ void check_flow_constants(int* errors) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    kg::Settings s;
    s.cv = 500. + 100. * (i % 12); s.R = 200. + 20. * (i % 8);
    const double temperature = 250. + 25. * (i % 80);
    const double ratio = i % 3 == 0 ? 1. - 1e-10 : .01 + .98 * (i % 100) / 100.;
    kg::Node a{.001, .001 * s.cv * temperature, .001, 0., 0., 0.};
    kg::Node b{a.mass * ratio, a.energy * ratio, a.volume, 0., 0., 0.};
    kg::Edge e; e.area = 1e-6; e.hydraulic_resistance_factor = 1. + i % 10;
    const double gamma = 1. + s.R / s.cv, pa = kg::pressure(a, s), pb = kg::pressure(b, s);
    const double lr = log1p((pb - pa) / pa);
    const double critical = pow(2. / (gamma + 1.), gamma / (gamma - 1.));
    const double f2 = pb / pa <= critical
        ? gamma * pow(2. / (gamma + 1.), (gamma + 1.) / (gamma - 1.))
        : 2. * gamma / (gamma - 1.) * exp(2. / gamma * lr) * (-expm1((gamma - 1.) / gamma * lr));
    const double reference = e.stencil_weight * e.cd * e.area * pa *
        sqrt(f2 / (s.R * kg::temperature(a, s) * e.hydraulic_resistance_factor));
    const auto constants = kg::flow_constants(s);
    const double cached = kg::flow(a, b, e, s, &constants);
    const double escape = bg::thermal_escape_intensity(a, e, s, 0.);
    const double cached_escape = bg::thermal_escape_intensity(a, e, s, 0., &constants);
    if (!isfinite(cached) || !isfinite(cached_escape) ||
        fabs(cached - reference) > 2e-14 * fabs(reference) + 1e-30 ||
        fabs(cached_escape - escape) > 2e-14 * fabs(escape) + 1e-30)
        atomicAdd(errors, 1);
}
int main() { try {
    std::vector<kg::Node> initial(4);
    for(int i=0;i<4;++i) initial[i]={.001,.001*718.*(300+50*i),.001,0.,1.,.0001};
    std::vector<kg::Edge> topology(24);
    std::vector<battery::GasChannelState> state(24);
    std::vector<int> starts(25),ids(24);
    for(int e=0;e<24;++e) {
        topology[e].a=e%3;topology[e].b=e%3+1;topology[e].area=1e-6;
        state[e].open=e%7==0;state[e].effective_area_m2=state[e].open?1e-6:0.;
        starts[e]=ids[e]=e;
    }
    starts[24]=24;
    auto* edges=upload(topology);auto* offsets=upload(starts);auto* indices=upload(ids);
    auto* active=upload(std::vector<int>(24));auto* order=upload(std::vector<int>(24));
    auto* proposals=upload(std::vector<bg::Proposal>(24));
    std::vector<kg::Node> reference;
    std::vector<kg::Clock> reference_clocks;
    std::vector<battery::GasChannelState> reference_channels;
    for(int optimized=0;optimized<2;++optimized) {
        auto* nodes=upload(initial);auto* next=upload(initial);auto* channels=upload(state);
        auto* clocks=upload(std::vector<kg::Clock>(24));
        bg::mark_open_maps<<<24,128>>>(24,offsets,indices,edges,channels,active);
        const int* mask=optimized?active:nullptr;
        void* args[]{&nodes,&next,&edges,&channels,&clocks,&proposals,&offsets,&indices,&order,&mask};
        check(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(run),2,64,args));
        auto result=initial;auto cs=state;std::vector<kg::Clock> visits(24);
        check(cudaMemcpy(result.data(),nodes,result.size()*sizeof(kg::Node),cudaMemcpyDeviceToHost));
        check(cudaMemcpy(cs.data(),channels,cs.size()*sizeof(cs[0]),cudaMemcpyDeviceToHost));
        check(cudaMemcpy(visits.data(),clocks,visits.size()*sizeof(visits[0]),cudaMemcpyDeviceToHost));
        if(!optimized){reference=result;reference_clocks=visits;reference_channels=cs;}
        else if(std::memcmp(reference.data(),result.data(),result.size()*sizeof(result[0])) ||
                std::memcmp(reference_clocks.data(),visits.data(),visits.size()*sizeof(visits[0])) ||
                std::memcmp(reference_channels.data(),cs.data(),cs.size()*sizeof(cs[0])))
            throw std::runtime_error("Skipping maps changed state, RNG visits or flux ledgers");
        for(const auto& c:visits) if(c.batches!=12) throw std::runtime_error("Closed map lost sweep epochs");
        cudaFree(nodes);cudaFree(next);cudaFree(channels);cudaFree(clocks);
    }
    cudaFree(edges);cudaFree(offsets);cudaFree(indices);cudaFree(active);cudaFree(order);cudaFree(proposals);
    auto* errors = upload(std::vector<int>(1));
    check_flow_constants<<<16,128>>>(errors);
    int failed = 0;
    check(cudaMemcpy(&failed, errors, sizeof(int), cudaMemcpyDeviceToHost));
    cudaFree(errors);
    if (failed) throw std::runtime_error("Cached gas-law constants changed flow");
    std::cout<<"Closed maps: bitwise identical state, clocks and ledgers; 2048 cached gas-law cases PASS\n";
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;} }
