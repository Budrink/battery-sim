#include "battery_native/gas/transport/region_packets.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <iostream>
#include <stdexcept>
namespace kg=battery::kawasaki;
namespace region=battery::gas_region;
struct Result { double mass=0, energy=0, species=0, routing=0, no_flow=0, contrast=0; int ok=0; };
__host__ __device__ void add(double* v,const kg::Node& x){
    v[0]+=x.mass;v[1]+=x.energy;v[2]+=x.chemical;v[3]+=x.oxidizer;v[4]+=x.vapor;v[5]+=x.latent;
}
__host__ __device__ Result check(int index) {
    kg::Settings s; s.R=287.;s.cv=718.;
    const int n=2+index%7;
    kg::Node a[8],b[8],ao[8],bo[8],unchanged[8];
    double mass=0,mt=0,chem=0,oxygen=0,vapor=0,latent=0;
    for(int i=0;i<n;++i){
        double t=300.+i*40.,v=(i+1)*1e-8,p=100000.+i*25000.;
        a[i]={};a[i].volume=v;a[i].mass=p*v/(s.R*t);a[i].solid_capacity=.1+i*.03;
        a[i].energy=(a[i].solid_capacity+s.cv*a[i].mass)*t;
        a[i].chemical=i%2 ? i*.002 : 0.;a[i].oxidizer=a[i].mass*.2;
        a[i].vapor=i%3 ? a[i].mass*.1 : 0.;a[i].latent=a[i].vapor*1000.;
        b[i]=a[i];b[i].mass*=.4;b[i].energy=(b[i].solid_capacity+s.cv*b[i].mass)*(700.-i*30.);
        mass+=a[i].mass;mt+=a[i].mass*t;chem+=a[i].chemical;
        oxygen+=a[i].oxidizer;vapor+=a[i].vapor;latent+=a[i].latent;
    }
    double f=.01+.29*(index%97)/96.;
    double q[6]{mass*f,mt*(s.cv+s.R)*f,chem*f,oxygen*f,vapor*f,latent*f},negative[6],zero[6]{};
    for(int j=0;j<6;++j)negative[j]=-q[j];
    Result result;
    if(!region::packet(n,a,negative,s,ao)||!region::packet(n,b,q,s,bo)||
       !region::packet(n,a,zero,s,unchanged))return result;
    int parent[8];double ext[8][6]{},inside[8][6]{};
    for(int i=0;i<n;++i)parent[i]=i-1;
    for(int j=0;j<6;++j)ext[0][j]=negative[j];
    if(!region::route(n,a,ao,parent,ext,inside))return result;
    double before[6]{},after[6]{};
    for(int i=0;i<n;++i){
        add(before,a[i]);add(before,b[i]);add(after,ao[i]);add(after,bo[i]);
        result.no_flow=fmax(result.no_flow,fabs(kg::pressure(unchanged[i],s)-kg::pressure(a[i],s)));
    }
    for(int j=0;j<6;++j){
        double e=fabs(after[j]-before[j])/fmax(1e-20,before[j]);
        if(j==0)result.mass=e;else if(j==1)result.energy=e;else result.species=fmax(result.species,e);
        result.routing=fmax(result.routing,fabs(inside[0][j])/fmax(1e-20,before[j]));
    }
    result.contrast=fabs(kg::pressure(ao[n-1],s)-kg::pressure(ao[0],s));
    // An overdraw must fail explicitly, rather than clamp or supply inventory.
    double bad[6]{-2*mass,0,0,0,0,0};
    if(region::packet(n,a,bad,s,unchanged))return result;
    result.ok=1;return result;
}
__global__ void run(Result* result){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<1024)result[i]=check(i);}
void cuda_check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
int main(){try{
    Result *device;cuda_check(cudaMalloc(&device,1024*sizeof(Result)));run<<<16,64>>>(device);
    cuda_check(cudaGetLastError());Result results[1024];cuda_check(cudaMemcpy(results,device,sizeof(results),cudaMemcpyDeviceToHost));cuda_check(cudaFree(device));
    double mass=0,energy=0,species=0,routing=0,difference=0,contrast=1e300;
    for(int i=0;i<1024;++i){auto cpu=check(i),gpu=results[i];
        if(!cpu.ok||!gpu.ok||gpu.no_flow!=0||gpu.contrast<1000)throw std::runtime_error("Packet/no-pressure-projection invariant");
        mass=fmax(mass,gpu.mass);energy=fmax(energy,gpu.energy);species=fmax(species,gpu.species);routing=fmax(routing,gpu.routing);contrast=fmin(contrast,gpu.contrast);
        difference=fmax(difference,fabs(cpu.contrast-gpu.contrast));
    }
    if(fmax(fmax(mass,energy),fmax(species,routing))>1e-12||difference>1e-7)throw std::runtime_error("Conservation or CPU/CUDA mismatch");
    std::cout<<"{\"cases\":1024,\"mass_relative\":"<<mass<<",\"energy_relative\":"<<energy<<",\"species_relative\":"<<species
             <<",\"routing_relative\":"<<routing<<",\"cpu_gpu_pressure_difference_pa\":"<<difference
             <<",\"minimum_retained_pressure_contrast_pa\":"<<contrast<<",\"no_flow_pressure_change_pa\":0}\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
