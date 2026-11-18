// Isolated CUDA replay of CPU-built global BE triangular endpoint factors.
// Kernel timing excludes nonlinear solve/factorization. No physical edge ledger.
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

#define CUDA(call) do { auto c=(call); if(c!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(c)); } while(0)
template<class T> std::vector<T> read(std::ifstream& in,size_t n) {
  std::vector<T> v(n);in.read(reinterpret_cast<char*>(v.data()),sizeof(T)*n);
  if(!in)throw std::runtime_error("truncated input");return v;
}
template<class T> T* device(const std::vector<T>& v) {
  T* p;CUDA(cudaMalloc(&p,v.size()*sizeof(T)));CUDA(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));return p;
}
struct Pass {
  int levels; const int *row,*donor,*offset,*nodes;
  const double *bm,*em,*be,*ee,*km,*ke,*om,*oe;
};
__host__ __device__ uint64_t mix(uint64_t x) {
  x=(x^(x>>30))*UINT64_C(0xbf58476d1ce4e5b9);
  x=(x^(x>>27))*UINT64_C(0x94d049bb133111eb);return x^(x>>31);
}
__host__ __device__ double uniform(uint64_t seed,int node,int pass) {
  return (mix(seed ^ ((uint64_t(node)+1)*UINT64_C(0x9e3779b97f4a7c15)) ^ ((uint64_t(pass)+1)*UINT64_C(0xd1b54a32d192ed03)))>>11)*0x1.0p-53;
}
__device__ double count(double k,double c,double u){return floor(__dadd_rn(__dmul_rn(k,c),u));}
__global__ void sample(int n,const double* initial,Pass lower,Pass upper,double* all_y,double* all_z,uint64_t seed,bool keep_passes=false) {
  const int replica=blockIdx.x;double* y=all_y+size_t(replica)*n*6;double* z=all_z+size_t(replica)*n*6;
  for(int a=threadIdx.x;a<n*6;a+=blockDim.x)y[a]=initial[a];__syncthreads();
  for(int pass=0;pass<2;++pass){
    if(pass&&keep_passes)z+=size_t(gridDim.x)*n*6;
    const Pass p=pass?upper:lower;
    for(int level=0;level<p.levels;++level){
      for(int pos=p.offset[level]+threadIdx.x/32;pos<p.offset[level+1];pos+=blockDim.x/32){
        const int lane=threadIdx.x%32,node=p.nodes[pos];double current[6]{};
        for(int edge=p.row[node]+lane;edge<p.row[node+1];edge+=32){
          const int donor=p.donor[edge];const double u=uniform(seed+replica,donor,pass);
          const double fm=(count(p.km[donor],p.em[edge],u)-count(p.km[donor],p.bm[edge],u))/p.km[donor];
          const double fe=(count(p.ke[donor],p.ee[edge],u)-count(p.ke[donor],p.be[edge],u))/p.ke[donor];
          for(int f=0;f<6;++f)current[f]+=(f==5?fe:fm)*z[donor*6+f];
        }
        for(int f=0;f<6;++f)for(int offset=16;offset;offset/=2)current[f]+=__shfl_down_sync(0xffffffff,current[f],offset);
        if(lane==0){
          const double u=uniform(seed+replica,node,pass);
          const double am=1.-count(p.km[node],p.om[node],u)/p.km[node];
          const double ae=1.-count(p.ke[node],p.oe[node],u)/p.ke[node];
          for(int f=0;f<6;++f){current[f]+=y[node*6+f];z[node*6+f]=current[f];y[node*6+f]=(f==5?ae:am)*current[f];}
        }
      }
      __syncthreads();
    }
  }
}
#ifndef GLOBAL_ENDPOINT_LIBRARY
int main(int argc,char** argv)try{
  if(argc<3)throw std::runtime_error("usage: global-lu-sampler FILE REPLICAS [REPEATS]");
  int replicas=std::stoi(argv[2]),repeats=argc>3?std::stoi(argv[3]):1;
  if(replicas<1||repeats<1)throw std::runtime_error("positive dimensions required");
  std::ifstream in(argv[1],std::ios::binary);auto header=read<int>(in,3);int n=header[0];
  if(header[1]!=2||header[2]!=6||n<1)throw std::runtime_error("bad header");
  auto initial=read<double>(in,n*6),volume=read<double>(in,n),capacity=read<double>(in,n),target=read<double>(in,n*2);
  Pass p[2];size_t factor_bytes=0;
  for(int pass=0;pass<2;++pass){
    auto dimensions=read<int>(in,2);int nnz=dimensions[0],levels=dimensions[1];p[pass].levels=levels;
    p[pass].row=device(read<int>(in,n+1));p[pass].donor=device(read<int>(in,nnz));
    p[pass].offset=device(read<int>(in,levels+1));p[pass].nodes=device(read<int>(in,n));
    p[pass].bm=device(read<double>(in,nnz));p[pass].em=device(read<double>(in,nnz));
    p[pass].be=device(read<double>(in,nnz));p[pass].ee=device(read<double>(in,nnz));
    p[pass].km=device(read<double>(in,n));p[pass].ke=device(read<double>(in,n));
    p[pass].om=device(read<double>(in,n));p[pass].oe=device(read<double>(in,n));
    factor_bytes+=sizeof(int)*(2*n+nnz+levels+2)+sizeof(double)*(4*nnz+4*n);
  }
  double *init=device(initial),*y,*z;size_t size=size_t(n)*6*replicas;
  CUDA(cudaMalloc(&y,size*sizeof(double)));CUDA(cudaMalloc(&z,size*sizeof(double)));
  sample<<<replicas,128>>>(n,init,p[0],p[1],y,z,97531);CUDA(cudaGetLastError());CUDA(cudaDeviceSynchronize());
  cudaEvent_t begin,end;CUDA(cudaEventCreate(&begin));CUDA(cudaEventCreate(&end));CUDA(cudaEventRecord(begin));
  for(int repeat=0;repeat<repeats;++repeat)sample<<<replicas,128>>>(n,init,p[0],p[1],y,z,97531+replicas*repeat);
  CUDA(cudaEventRecord(end));CUDA(cudaEventSynchronize(end));float ms;CUDA(cudaEventElapsedTime(&ms,begin,end));
  std::vector<double> values(size);CUDA(cudaMemcpy(values.data(),y,size*sizeof(double),cudaMemcpyDeviceToHost));
  std::array<double,6> before{},balance{};for(int i=0;i<n;++i)for(int f=0;f<6;++f)before[f]+=initial[i*6+f];
  std::vector<double> mean(n*2),square(n*2);int failed=0;
  for(int rep=0;rep<replicas;++rep){
    std::array<double,6> after{};bool bad=false;
    for(int i=0;i<n;++i){const double* x=&values[(size_t(rep)*n+i)*6];
      for(int f=0;f<6;++f){after[f]+=x[f];bad|=!std::isfinite(x[f])||x[f]<0.;}bad|=x[0]<=0.||x[5]<=0.;
      double t=x[5]/(x[0]+capacity[i]),v[2]={300*t,101325*x[0]*t/volume[i]};
      for(int f=0;f<2;++f){double d=v[f]-target[i*2+f];mean[i*2+f]+=d;square[i*2+f]+=d*d;}
    }
    failed+=bad;for(int f=0;f<6;++f)balance[f]=std::max(balance[f],abs(after[f]-before[f])/std::max(abs(before[f]),1e-300));
  }
  std::array<double,2> err{},bound{};
  for(int i=0;i<n;++i)for(int f=0;f<2;++f){int k=i*2+f;double avg=mean[k]/replicas;
    double sem=replicas>1?sqrt(std::max(0.,(square[k]-mean[k]*avg)/(replicas-1)/replicas)):0.;
    err[f]=std::max(err[f],abs(avg)/target[k]);bound[f]=std::max(bound[f],(abs(avg)+4*sem)/target[k]);
  }
  std::cout<<std::setprecision(17)<<"{\"scope\":\"CUDA triangular sampler only, CPU-built one-stage global BE target; no physical face ledger or Sik\",\"qualified\":false,\"nodes\":"<<n<<",\"replicas\":"<<replicas<<",\"repeats\":"<<repeats<<",\"kernel_total_ms\":"<<ms<<",\"kernel_ms_per_launch\":"<<ms/repeats<<",\"factor_bytes\":"<<factor_bytes<<",\"work_bytes\":"<<(2*size*sizeof(double))<<",\"failed_replicas\":"<<failed<<",\"max_balance_relative\":[";
  for(int f=0;f<6;++f)std::cout<<(f?",":"")<<balance[f];
  std::cout<<"],\"max_mean_error_relative\":["<<err[0]<<","<<err[1]<<"],\"max_error_plus_4sem_relative\":["<<bound[0]<<","<<bound[1]<<"]}\n";
  return failed?2:0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
#endif
