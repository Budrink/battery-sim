// Isolated sparse 2x2 block LU on actual nonlinear Newton matrices.
// Symbolic topology is CPU-built. No numeric boosting or physical changes.
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>
namespace cg=cooperative_groups;
#define CUDA(c) do{auto s=(c);if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}while(0)
template<class T> std::vector<T> read(std::ifstream& in,size_t n){std::vector<T> v(n);in.read((char*)v.data(),n*sizeof(T));if(!in)throw std::runtime_error("truncated input");return v;}
template<class T> T* device(const std::vector<T>& v){T* p;CUDA(cudaMalloc(&p,v.size()*sizeof(T)));CUDA(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));return p;}
struct Block{double a,b,c,d;};
__device__ Block product(Block a,Block b){return {a.a*b.a+a.b*b.c,a.a*b.b+a.b*b.d,a.c*b.a+a.d*b.c,a.c*b.b+a.d*b.d};}
__device__ Block inverse(Block a){double scale=fmax(fmax(fabs(a.a),fabs(a.b)),fmax(fabs(a.c),fabs(a.d)));a.a/=scale;a.b/=scale;a.c/=scale;a.d/=scale;double det=(a.a*a.d-a.b*a.c)*scale;return {a.d/det,-a.b/det,-a.c/det,a.a/det};}
struct Graph{int n,nnz,levels[2];const int *row,*col,*diag,*lower,*lower_offset,*left,*src,*group_start,*group_target,*group_levels,*level_offset[2],*nodes[2];};
__device__ void solve(const Graph& g,const Block* lu,const Block* diag_inv,const double* b,double* x,cg::grid_group grid){
 const int lane=threadIdx.x%32,warp=(blockIdx.x*blockDim.x+threadIdx.x)/32,warps=gridDim.x*blockDim.x/32;
 for(int direction=0;direction<2;++direction)for(int level=0;level<g.levels[direction];++level){
  for(int pos=g.level_offset[direction][level]+warp;pos<g.level_offset[direction][level+1];pos+=warps){
   int node=g.nodes[direction][pos];double a=0.,b0=0.;
   int start=direction?g.diag[node]+1:g.row[node],end=direction?g.row[node+1]:g.diag[node];
   for(int k=start+lane;k<end;k+=32){int j=g.col[k];Block v=lu[k];a+=v.a*x[2*j]+v.b*x[2*j+1];b0+=v.c*x[2*j]+v.d*x[2*j+1];}
   for(int offset=16;offset;offset/=2){a+=__shfl_down_sync(0xffffffff,a,offset);b0+=__shfl_down_sync(0xffffffff,b0,offset);}
   if(!lane){if(direction){double p=x[2*node]-a,q=x[2*node+1]-b0;Block inv=diag_inv[node];x[2*node]=inv.a*p+inv.b*q;x[2*node+1]=inv.c*p+inv.d*q;}else{x[2*node]=b[2*node]-a;x[2*node+1]=b[2*node+1]-b0;}}
  }
  grid.sync();
 }
}
__global__ void factor_solve(Graph g,const Block* original,Block* lu,Block* diag_inv,const double* b,double* x){
 auto grid=cg::this_grid();int thread=blockIdx.x*blockDim.x+threadIdx.x;
 for(int k=thread;k<g.nnz;k+=gridDim.x*blockDim.x)lu[k]=original[k];grid.sync();
 for(int level=0;level<g.levels[0];++level){
  for(int pos=g.level_offset[0][level]+thread;pos<g.level_offset[0][level+1];pos+=gridDim.x*blockDim.x){int node=g.nodes[0][pos];diag_inv[node]=inverse(lu[g.diag[node]]);}
  grid.sync();
  for(int pos=g.lower_offset[level]+thread;pos<g.lower_offset[level+1];pos+=gridDim.x*blockDim.x){int k=g.lower[pos];lu[k]=product(lu[k],diag_inv[g.col[k]]);}
  grid.sync();
  for(int group=g.group_levels[level]+thread;group<g.group_levels[level+1];group+=gridDim.x*blockDim.x){
   int target=g.group_target[group];Block v=lu[target];
   for(int pos=g.group_start[group];pos<g.group_start[group+1];++pos){Block change=product(lu[g.left[pos]],lu[g.src[pos]]);v.a-=change.a;v.b-=change.b;v.c-=change.c;v.d-=change.d;}
   lu[target]=v;
  }
  grid.sync();
 }
 solve(g,lu,diag_inv,b,x,grid);
}
__global__ void refine(Graph g,const Block* original,const Block* lu,const Block* diag_inv,const double* b,double* x,double* residual,double* delta){
 auto grid=cg::this_grid();int thread=blockIdx.x*blockDim.x+threadIdx.x;
 for(int node=thread;node<g.n;node+=gridDim.x*blockDim.x){double a=0.,b0=0.;for(int k=g.row[node];k<g.row[node+1];++k){int j=g.col[k];Block v=original[k];a+=v.a*x[2*j]+v.b*x[2*j+1];b0+=v.c*x[2*j]+v.d*x[2*j+1];}residual[2*node]=b[2*node]-a;residual[2*node+1]=b[2*node+1]-b0;}
 grid.sync();solve(g,lu,diag_inv,residual,delta,grid);
 for(int i=thread;i<2*g.n;i+=gridDim.x*blockDim.x)x[i]+=delta[i];
}
#ifndef GLOBAL_ENDPOINT_LIBRARY
int main(int argc,char** argv)try{
 if(argc<2)throw std::runtime_error("usage: block-lu FILE [BLOCKS] [REPEATS]");int blocks=argc>2?std::stoi(argv[2]):16,repeats=argc>3?std::stoi(argv[3]):10;
 std::ifstream in(argv[1],std::ios::binary);auto h=read<int>(in,7);Graph g{};g.n=h[0];g.nnz=h[1];g.levels[0]=h[4];g.levels[1]=h[5];int n=g.n;
 auto rows=read<int>(in,n+1),cols=read<int>(in,g.nnz);g.row=device(rows);g.col=device(cols);g.diag=device(read<int>(in,n));
 g.lower=device(read<int>(in,h[2]));g.lower_offset=device(read<int>(in,h[4]+1));g.left=device(read<int>(in,h[3]));g.src=device(read<int>(in,h[3]));
 g.group_start=device(read<int>(in,h[6]+1));g.group_target=device(read<int>(in,h[6]));g.group_levels=device(read<int>(in,h[4]+1));
 for(int d=0;d<2;++d){g.level_offset[d]=device(read<int>(in,g.levels[d]+1));g.nodes[d]=device(read<int>(in,n));}
 auto original=read<Block>(in,g.nnz);auto b=read<double>(in,n*2),target=read<double>(in,n*2);
 Block* a=device(original),*lu=device(original),*inv;CUDA(cudaMalloc(&inv,n*sizeof(Block)));
 double *rhs=device(b),*x=device(b),*r=device(b),*delta=device(b);
 void* factor_args[]={&g,&a,&lu,&inv,&rhs,&x};void* refine_args[]={&g,&a,&lu,&inv,&rhs,&x,&r,&delta};
 int dev;CUDA(cudaGetDevice(&dev));cudaDeviceProp prop;CUDA(cudaGetDeviceProperties(&prop,dev));int active;CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,factor_solve,128,0));
 if(blocks<1||blocks>active*prop.multiProcessorCount)throw std::runtime_error("cooperative grid exceeds residency");
 CUDA(cudaLaunchCooperativeKernel((void*)factor_solve,blocks,128,factor_args));CUDA(cudaDeviceSynchronize());
 cudaEvent_t begin,end;CUDA(cudaEventCreate(&begin));CUDA(cudaEventCreate(&end));CUDA(cudaEventRecord(begin));
 for(int repeat=0;repeat<repeats;++repeat)CUDA(cudaLaunchCooperativeKernel((void*)factor_solve,blocks,128,factor_args));
 CUDA(cudaEventRecord(end));CUDA(cudaEventSynchronize(end));float ms;CUDA(cudaEventElapsedTime(&ms,begin,end));
 std::vector<double> result(n*2);CUDA(cudaMemcpy(result.data(),x,n*2*sizeof(double),cudaMemcpyDeviceToHost));
 auto check=[&](){long double rr=0.,bb=0.,xx=0.,dd=0.;for(int i=0;i<n;++i){long double sum[2]{};for(int k=rows[i];k<rows[i+1];++k){int j=cols[k];auto v=original[k];sum[0]+=(long double)v.a*result[2*j]+(long double)v.b*result[2*j+1];sum[1]+=(long double)v.c*result[2*j]+(long double)v.d*result[2*j+1];}for(int f=0;f<2;++f){long double diff=sum[f]-b[2*i+f];rr+=diff*diff;bb+=(long double)b[2*i+f]*b[2*i+f];xx+=(long double)target[2*i+f]*target[2*i+f];dd+=pow((long double)result[2*i+f]-target[2*i+f],2);}}return std::array<double,2>{(double)sqrtl(rr/bb),(double)sqrtl(dd/xx)};};
 auto raw=check();CUDA(cudaEventRecord(begin));for(int repeat=0;repeat<2;++repeat)CUDA(cudaLaunchCooperativeKernel((void*)refine,blocks,128,refine_args));CUDA(cudaEventRecord(end));CUDA(cudaEventSynchronize(end));float refine_ms;CUDA(cudaEventElapsedTime(&refine_ms,begin,end));CUDA(cudaMemcpy(result.data(),x,n*2*sizeof(double),cudaMemcpyDeviceToHost));auto final=check();
 std::cout<<std::setprecision(17)<<"{\"source\":\""<<argv[1]<<"\",\"nodes\":"<<n<<",\"blocks\":"<<blocks<<",\"repeats\":"<<repeats<<",\"factor_solve_ms\":"<<ms/repeats<<",\"two_refinement_ms\":"<<refine_ms<<",\"raw_residual\":"<<raw[0]<<",\"raw_solution_difference\":"<<raw[1]<<",\"refined_residual\":"<<final[0]<<",\"refined_solution_difference\":"<<final[1]<<",\"boost\":false}\n";
 return !std::isfinite(final[0])||final[0]>1e-8?2:0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}

// C interface for isolated nonlinear CPU-orchestrated CUDA qualification.
struct Context {
 Graph g{};int blocks;Block *a,*lu,*inv;double *rhs,*x,*r,*delta;
 Context(const char* file,int grid_blocks):blocks(grid_blocks){
  std::ifstream in(file,std::ios::binary);auto h=read<int>(in,7);g.n=h[0];g.nnz=h[1];g.levels[0]=h[4];g.levels[1]=h[5];int n=g.n;
  g.row=device(read<int>(in,n+1));g.col=device(read<int>(in,g.nnz));g.diag=device(read<int>(in,n));
  g.lower=device(read<int>(in,h[2]));g.lower_offset=device(read<int>(in,h[4]+1));g.left=device(read<int>(in,h[3]));g.src=device(read<int>(in,h[3]));
  g.group_start=device(read<int>(in,h[6]+1));g.group_target=device(read<int>(in,h[6]));g.group_levels=device(read<int>(in,h[4]+1));
  for(int d=0;d<2;++d){g.level_offset[d]=device(read<int>(in,g.levels[d]+1));g.nodes[d]=device(read<int>(in,n));}
  auto original=read<Block>(in,g.nnz);auto b=read<double>(in,n*2);a=device(original);lu=device(original);CUDA(cudaMalloc(&inv,n*sizeof(Block)));
  rhs=device(b);x=device(b);r=device(b);delta=device(b);
 }
 ~Context(){
  for(const void* p:{(const void*)g.row,(const void*)g.col,(const void*)g.diag,(const void*)g.lower,(const void*)g.lower_offset,(const void*)g.left,(const void*)g.src,(const void*)g.group_start,(const void*)g.group_target,(const void*)g.group_levels,(const void*)g.level_offset[0],(const void*)g.level_offset[1],(const void*)g.nodes[0],(const void*)g.nodes[1],(const void*)a,(const void*)lu,(const void*)inv,(const void*)rhs,(const void*)x,(const void*)r,(const void*)delta})cudaFree((void*)p);
 }
};
static thread_local std::string last_error;
extern "C" const char* block_lu_error(){return last_error.c_str();}
extern "C" void* block_lu_create(const char* file,int blocks){try{return new Context(file,blocks);}catch(const std::exception& e){last_error=e.what();return nullptr;}}
extern "C" void block_lu_destroy(void* context){delete (Context*)context;}
extern "C" int block_lu_solve(void* context,const double* values,const double* b,double* answer,int refinements){try{
 auto& c=*(Context*)context;auto& g=c.g;
 CUDA(cudaMemcpy(c.a,values,g.nnz*sizeof(Block),cudaMemcpyHostToDevice));CUDA(cudaMemcpy(c.rhs,b,g.n*2*sizeof(double),cudaMemcpyHostToDevice));
 void* args[]={&g,&c.a,&c.lu,&c.inv,&c.rhs,&c.x};CUDA(cudaLaunchCooperativeKernel((void*)factor_solve,c.blocks,128,args));
 void* refinement_args[]={&g,&c.a,&c.lu,&c.inv,&c.rhs,&c.x,&c.r,&c.delta};
 for(int step=0;step<refinements;++step)CUDA(cudaLaunchCooperativeKernel((void*)refine,c.blocks,128,refinement_args));
 CUDA(cudaMemcpy(answer,c.x,g.n*2*sizeof(double),cudaMemcpyDeviceToHost));return 0;
 }catch(const std::exception& e){last_error=e.what();return 1;}}
#endif
