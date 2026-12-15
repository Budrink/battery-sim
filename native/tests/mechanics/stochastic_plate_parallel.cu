#include <cuda_runtime.h>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include "battery_native/mechanics/stochastic_plate.hpp"
#include "battery_native/mechanics/rupture_random.hpp"
#include "../../core/src/mechanics/stochastic_plate_parallel.cuh"
struct State {
    double opening[257]{},hazards[257]{},rates[257]{};
    unsigned long long events[257]{};
    int n=0;bool tied=false;
};
struct Access {
    State* s;
    __device__ int size()const{return s->n;}
    __device__ double open(int i)const{return s->opening[i];}
    __device__ double hazard(int i)const{return s->hazards[i];}
    __device__ double threshold(int i)const {
        return s->tied?.5:battery::area_event_exponential(991+i,s->events[i],0);
    }
    __device__ double event_rate(int i)const {
        if(open(i)>=1.)return 0.;
        const double adjacent=fmax(i?open(i-1):0.,i+1<size()?open(i+1):0.);
        return (1.+adjacent)*(1.-open(i))/fmin(.005,1.-open(i));
    }
    __device__ void add_hazard(int i,double h){s->hazards[i]+=h;}
    __device__ void fire(int i,int){s->hazards[i]=fmax(0.,hazard(i)-threshold(i));
        ++s->events[i];s->opening[i]=fmin(1.,open(i)+.005);}
};
__global__ void serial(State* s,double dt){Access a{s};battery::advance_stochastic_plate(a,dt);}
__global__ void parallel(State* s,double dt){Access a{s};battery::advance_stochastic_plate_parallel<128>(a,dt,s->rates);}
void check(cudaError_t c){if(c!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(c));}
int main(){try {
    State *a,*b;check(cudaMallocManaged(&a,sizeof(State)));check(cudaMallocManaged(&b,sizeof(State)));
    for(int n:{3,129,257})for(bool tied:{false,true})for(double dt:{.01,.3}) {
        *a=State{};a->n=n;a->tied=tied;*b=*a;
        serial<<<1,1>>>(a,dt);parallel<<<1,128>>>(b,dt);check(cudaDeviceSynchronize());
        for(int i=0;i<n;++i)if(a->opening[i]!=b->opening[i] || a->hazards[i]!=b->hazards[i] || a->events[i]!=b->events[i])
            throw std::runtime_error("Parallel surface changed event order or hazard arithmetic");
    }
    check(cudaFree(a));check(cudaFree(b));std::cout<<"Parallel/serial stochastic surfaces bit-identical, including ties and >128 pixels\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
