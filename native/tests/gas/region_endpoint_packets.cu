#include "battery_native/gas/transport/region_endpoint_packets.hpp"
#include "battery_native/gas/transport/finite_endpoint_transfer.hpp"
#include <cuda_runtime.h>
#include <iostream>
#include <stdexcept>
namespace kg=battery::kawasaki;
namespace region=battery::gas_region;
namespace ep=battery::gas_endpoint;
struct Result {double balance=0.,divergence=0.,proxy=0.,no_flow=0.;int ok=0;};
__host__ __device__ void values(const kg::Node& a,double* v){v[0]=a.mass;v[1]=a.energy;v[2]=a.chemical;v[3]=a.oxidizer;v[4]=a.vapor;v[5]=a.latent;}
__host__ __device__ Result check(int k){
 kg::Settings s;kg::Node a[8],b[8],ao[8],bo[8],unchanged[8];int n=1+k%8;Result r;
 for(int i=0;i<n;++i){a[i]={};a[i].volume=(i+1)*1e-8;a[i].mass=(100000.+i*10000.)*a[i].volume/(s.R*(300.+40*i));
  a[i].solid_capacity=.1+i*.03;a[i].energy=(a[i].solid_capacity+s.cv*a[i].mass)*(300.+40*i);
  a[i].chemical=i*.003;a[i].oxidizer=a[i].mass*.2;a[i].vapor=a[i].mass*.1;a[i].latent=a[i].vapor*1000.;
  b[i]=a[i];b[i].mass*=.4;b[i].energy=(b[i].solid_capacity+s.cv*b[i].mass)*(700.-30*i);}
 auto at=region::endpoint_total(n,a,s),bt=region::endpoint_total(n,b,s),x=at,y=bt;
 double actual=0.;for(int i=0;i<n;++i)actual+=a[i].energy;r.proxy=fabs(actual-at.energy)/actual;
 kg::Edge edge{0,1,1e-7,.7};auto tr=ep::transfer(x,y,edge,s,.025,2,4096,ep::uniform(2*k),ep::uniform(2*k+1));
 if(!tr.ok)return r;
 double av[6],bv[6],ia[6],ib[6],zero[6]{};values(at,av);values(bt,bv);
 for(int f=0;f<6;++f){ia[f]=bv[f]*(f==1?tr.energy_ba:tr.mass_ba);ib[f]=av[f]*(f==1?tr.energy_ab:tr.mass_ab);}
 if(!region::endpoint_packet(n,a,tr.mass_ab,tr.energy_ab,ia,ao)||!region::endpoint_packet(n,b,tr.mass_ba,tr.energy_ba,ib,bo)||!region::endpoint_packet(n,a,0.,0.,zero,unchanged))return r;
 double va[6]{},vb[6]{};
 for(int i=0;i<n;++i){double aa[6],bb[6];values(ao[i],aa);values(bo[i],bb);
  for(int f=0;f<6;++f){va[f]+=aa[f];vb[f]+=bb[f];}
  r.no_flow=fmax(r.no_flow,fabs(kg::pressure(a[i],s)-kg::pressure(unchanged[i],s)));
  if(a[i].solid_capacity!=ao[i].solid_capacity||b[i].solid_capacity!=bo[i].solid_capacity)return r;
 }
 double xx[6],yy[6];values(x,xx);values(y,yy);
 for(int f=0;f<6;++f){double scale=fmax(1e-20,av[f]+bv[f]);r.balance=fmax(r.balance,fabs(va[f]+vb[f]-av[f]-bv[f])/scale);
  r.divergence=fmax(r.divergence,fmax(fabs(va[f]-xx[f]),fabs(vb[f]-yy[f]))/scale);}
 if(region::endpoint_packet(n,a,1.1,0.,zero,unchanged))return r;
 r.ok=1;return r;
}
__global__ void run(Result* out){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<1024)out[i]=check(i);}
void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
int main(){try{Result*dev;ck(cudaMalloc(&dev,1024*sizeof(Result)));run<<<16,64>>>(dev);ck(cudaGetLastError());Result out[1024];ck(cudaMemcpy(out,dev,sizeof(out),cudaMemcpyDeviceToHost));ck(cudaFree(dev));
 double worst=0.;for(int i=0;i<1024;++i){auto cpu=check(i);for(auto r:{cpu,out[i]}){if(!r.ok||r.no_flow!=0.)throw std::runtime_error("Endpoint packet invariants");worst=fmax(worst,fmax(r.proxy,fmax(r.balance,r.divergence)));}}
 if(worst>1e-12)throw std::runtime_error("Endpoint six-inventory conservation");
 std::cout<<"{\"cpu_and_cuda_cases\":1024,\"max_relative_error\":"<<worst<<",\"no_flow_pressure_change_pa\":0}\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
