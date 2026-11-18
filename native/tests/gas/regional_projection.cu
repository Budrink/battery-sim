#include "battery_native/gas/transport/region_equilibrium.hpp"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
namespace kg=battery::kawasaki;
struct Result{int ok;double mass,energy,pressure,root,temp_change;};
__host__ __device__ Result test(int z){
 kg::Settings s;kg::Node old[8],out[8],total{};double ext[8][6]{},inside[8][6]{};int parent[8];
 int n=2+z%7;double initial_energy=0.;
 for(int i=0;i<n;++i){double t=300.+(z%3==0?0:i*60.);auto&a=old[i];a.volume=1e-8*(1+i*.1);a.solid_capacity=.4+i*.1;
  a.mass=1e5*a.volume/(s.R*t)*(z%3==2?1.+.1*i:1.);a.energy=(a.solid_capacity+s.cv*a.mass)*t;
  a.chemical=a.mass*1e6;a.oxidizer=.2*a.mass;a.vapor=.1*a.mass;a.latent=a.mass*1e4;
  total.mass+=a.mass;total.chemical+=a.chemical;total.oxidizer+=a.oxidizer;total.vapor+=a.vapor;total.latent+=a.latent;
  parent[i]=i-1;initial_energy+=a.energy;
 }
 if(z%5){int i=z%n;double dm=old[i].mass*(z%2?.1:-.1);ext[i][0]=dm;ext[i][1]=dm*(s.cv+s.R)*kg::temperature(old[i],s);
  ext[i][2]=dm*1e6;ext[i][3]=dm*.2;ext[i][4]=dm*.1;ext[i][5]=dm*1e4;
  total.mass+=dm;total.chemical+=ext[i][2];total.oxidizer+=ext[i][3];total.vapor+=ext[i][4];total.latent+=ext[i][5];initial_energy+=ext[i][1];
 }
 Result r{};r.ok=battery::gas_region::project(n,old,parent,ext,total,s,out,inside);if(!r.ok)return r;
 double m=0.,e=0.,pmin=1e300,pmax=0.;
 for(int i=0;i<n;++i){m+=out[i].mass;e+=out[i].energy;double p=kg::pressure(out[i],s);pmin=fmin(pmin,p);pmax=fmax(pmax,p);r.temp_change=fmax(r.temp_change,fabs(kg::temperature(out[i],s)-kg::temperature(old[i],s)));}
 r.mass=fabs(m-total.mass)/total.mass;r.energy=fabs(e-initial_energy)/initial_energy;r.pressure=(pmax-pmin)/pmax;
 for(int f=0;f<6;++f)r.root=fmax(r.root,fabs(inside[0][f]));return r;
}
__global__ void run(Result* r){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<1024)r[i]=test(i);}
int main(){Result *d;cudaMalloc(&d,1024*sizeof(Result));run<<<8,128>>>(d);Result gpu[1024];auto code=cudaMemcpy(gpu,d,sizeof(gpu),cudaMemcpyDeviceToHost);if(code){fprintf(stderr,"CUDA %s\n",cudaGetErrorString(code));return 2;}
 double maxm=0,maxe=0,maxp=0,maxr=0,maxdiff=0,staticT=0;
 for(int i=0;i<1024;++i){auto c=test(i);auto g=gpu[i];if(!c.ok||!g.ok){printf("projection failed %d CPU%d GPU%d\n",i,c.ok,g.ok);return 3;}
  maxm=fmax(maxm,g.mass);maxe=fmax(maxe,g.energy);maxp=fmax(maxp,g.pressure);maxr=fmax(maxr,g.root);maxdiff=fmax(maxdiff,fabs(c.temp_change-g.temp_change));if(i%5==0&&i%3!=2)staticT=fmax(staticT,g.temp_change);
 }
 printf("{\"cases\":1024,\"mass_relative\":%.17g,\"energy_relative\":%.17g,\"pressure_relative\":%.17g,\"root_absolute\":%.17g,\"cpu_gpu_T_difference\":%.17g,\"equilibrium_T_change\":%.17g}\n",maxm,maxe,maxp,maxr,maxdiff,staticT);
 return maxm>1e-12||maxe>1e-12||maxp>1e-10||maxr>1e-9||maxdiff>1e-9||staticT>1e-10;
}
