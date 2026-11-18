// CUDA physical-channel path counts by reverse differentiation of LU DAGs.
// Frozen CPU factors only. No fitted routing, state clamps, or Sik claim.
#define main global_lu_sampler_benchmark_main
#include "global_lu_sampler.cu"
#undef main
#include <cooperative_groups.h>
namespace cg=cooperative_groups;
__global__ void sample_cooperative(int n,const double* initial,Pass lower,Pass upper,double* all_y,double* all_z,uint64_t seed,int replicas,int replica){
 auto grid=cg::this_grid();int thread=blockIdx.x*blockDim.x+threadIdx.x,lane=thread%32,warp=thread/32,warps=gridDim.x*blockDim.x/32;
 double* y=all_y+size_t(replica)*n*6;
 for(int i=thread;i<n*6;i+=gridDim.x*blockDim.x)y[i]=initial[i];grid.sync();
 for(int pass=0;pass<2;++pass){Pass p=pass?upper:lower;double* z=all_z+(size_t(pass)*replicas+replica)*n*6;
  for(int level=0;level<p.levels;++level){
   for(int pos=p.offset[level]+warp;pos<p.offset[level+1];pos+=warps){int node=p.nodes[pos];double current[6]{};
    for(int edge=p.row[node]+lane;edge<p.row[node+1];edge+=32){int donor=p.donor[edge];double u=uniform(seed+replica,donor,pass);
     double fm=(count(p.km[donor],p.em[edge],u)-count(p.km[donor],p.bm[edge],u))/p.km[donor],fe=(count(p.ke[donor],p.ee[edge],u)-count(p.ke[donor],p.be[edge],u))/p.ke[donor];
     for(int f=0;f<6;++f)current[f]+=(f==5?fe:fm)*z[donor*6+f];}
    for(int f=0;f<6;++f)for(int offset=16;offset;offset/=2)current[f]+=__shfl_down_sync(0xffffffff,current[f],offset);
    if(!lane){double u=uniform(seed+replica,node,pass),am=1.-count(p.km[node],p.om[node],u)/p.km[node],ae=1.-count(p.ke[node],p.oe[node],u)/p.ke[node];for(int f=0;f<6;++f){current[f]+=y[node*6+f];z[node*6+f]=current[f];y[node*6+f]=(f==5?ae:am)*current[f];}}
   }
   grid.sync();
  }
 }
}
struct LedgerGraph {
 int n,nnz,ne,levels,pass_nnz[2];
 const int *row,*col,*diag,*leveloffset,*nodes,*loweroffset,*lower,*upperoffset,*upper;
 const int *lo_offset,*lo_src,*lo_target,*up_offset,*up_left,*up_target,*column_offset,*column_lower,*pass_slot[2];
 const int2 *edges,*edge_slots;const double2 *lu,*weight;
};
__device__ double carrier(double2 v,int field){return field==5?v.y:v.x;}
__global__ void initialize_ledger(LedgerGraph g,Pass lower,Pass upper,const double* z,int replicas,int replica,uint64_t seed,double* gradient){
 int thread=blockIdx.x*blockDim.x+threadIdx.x;
 for(int pass=0;pass<2;++pass){Pass p=pass?upper:lower;
  for(int e=thread;e<g.pass_nnz[pass];e+=gridDim.x*blockDim.x){
   int donor=p.donor[e],slot=g.pass_slot[pass][e];double u=uniform(seed+replica,donor,pass);
   double fm=(count(p.km[donor],p.em[e],u)-count(p.km[donor],p.bm[e],u))/p.km[donor],fe=(count(p.ke[donor],p.ee[e],u)-count(p.ke[donor],p.be[e],u))/p.ke[donor];
   for(int f=0;f<6;++f){double factor=carrier(g.lu[slot],f),traffic=(f==5?fe:fm)*z[(size_t(pass)*replicas+replica)*g.n*6+donor*6+f];gradient[slot*6+f]=factor!=0.?traffic/factor:0.;}
  }
 }
 for(int node=thread;node<g.n;node+=gridDim.x*blockDim.x)for(int f=0;f<6;++f)gradient[g.diag[node]*6+f]=-z[(size_t(replicas)+replica)*g.n*6+node*6+f]/carrier(g.lu[g.diag[node]],f);
}
__global__ void reverse_ledger(LedgerGraph g,double* gradient){
 auto grid=cg::this_grid();int thread=blockIdx.x*blockDim.x+threadIdx.x,lane=thread%32,warp=thread/32,warps=gridDim.x*blockDim.x/32;
 for(int level=g.levels-1;level>=0;--level){
  for(int pos=g.loweroffset[level]+warp;pos<g.loweroffset[level+1];pos+=warps){
   int lower=g.lower[pos];double sum[6]{};
   for(int update=g.lo_offset[lower]+lane;update<g.lo_offset[lower+1];update+=32){double2 value=g.lu[g.lo_src[update]];int target=g.lo_target[update];for(int f=0;f<6;++f)sum[f]-=gradient[target*6+f]*carrier(value,f);}
   for(int f=0;f<6;++f){for(int offset=16;offset;offset/=2)sum[f]+=__shfl_down_sync(0xffffffff,sum[f],offset);if(!lane)gradient[lower*6+f]+=sum[f];}
  }
  grid.sync();
  for(int pos=g.upperoffset[level]+warp;pos<g.upperoffset[level+1];pos+=warps){
   int upper=g.upper[pos];double sum[6]{};
   for(int update=g.up_offset[upper]+lane;update<g.up_offset[upper+1];update+=32){double2 value=g.lu[g.up_left[update]];int target=g.up_target[update];for(int f=0;f<6;++f)sum[f]-=gradient[target*6+f]*carrier(value,f);}
   for(int f=0;f<6;++f){for(int offset=16;offset;offset/=2)sum[f]+=__shfl_down_sync(0xffffffff,sum[f],offset);if(!lane)gradient[upper*6+f]+=sum[f];}
  }
  grid.sync();
  for(int pos=g.leveloffset[level]+warp;pos<g.leveloffset[level+1];pos+=warps){
   int node=g.nodes[pos],diagonal=g.diag[node];double sum[6]{};double2 d=g.lu[diagonal];
   for(int entry=g.column_offset[node]+lane;entry<g.column_offset[node+1];entry+=32){int lower=g.column_lower[entry];double2 value=g.lu[lower];for(int f=0;f<6;++f){double grad=gradient[lower*6+f];sum[f]-=grad*carrier(value,f)/carrier(d,f);gradient[lower*6+f]=grad/carrier(d,f);}}
   for(int f=0;f<6;++f){for(int offset=16;offset;offset/=2)sum[f]+=__shfl_down_sync(0xffffffff,sum[f],offset);if(!lane)gradient[diagonal*6+f]+=sum[f];}
  }
  grid.sync();
 }
}
__global__ void physical_faces(LedgerGraph g,const double* gradient,double* flow){
 int edge=blockIdx.x*blockDim.x+threadIdx.x;if(edge>=g.ne)return;int2 slots=g.edge_slots[edge];
 for(int direction=0;direction<2;++direction){int slot=direction?slots.y:slots.x;double2 weight=g.weight[edge*2+direction];for(int f=0;f<6;++f)flow[(edge*2+direction)*6+f]=-carrier(weight,f)*gradient[slot*6+f];}
}
#ifndef GLOBAL_ENDPOINT_LIBRARY
int main(int argc,char** argv)try{
 if(argc!=4&&argc!=5)throw std::runtime_error("usage: global-lu-face-ledger SAMPLER_INPUT LEDGER_INPUT REPLICAS [cooperative]");bool cooperative=argc==5&&std::string(argv[4])=="cooperative";int replicas=std::stoi(argv[3]);if(replicas<2)throw std::runtime_error("at least two replicas for SEM");
 std::ifstream in(argv[1],std::ios::binary);auto h=read<int>(in,3);int n=h[0];if(h[1]!=2||h[2]!=6)throw std::runtime_error("bad sampler header");
 auto initial=read<double>(in,n*6),volume=read<double>(in,n),capacity=read<double>(in,n),target=read<double>(in,n*2);Pass p[2];int pass_nnz[2];
 for(int pass=0;pass<2;++pass){auto dim=read<int>(in,2);int nnz=dim[0],levels=dim[1];pass_nnz[pass]=nnz;p[pass].levels=levels;
  p[pass].row=device(read<int>(in,n+1));p[pass].donor=device(read<int>(in,nnz));p[pass].offset=device(read<int>(in,levels+1));p[pass].nodes=device(read<int>(in,n));
  p[pass].bm=device(read<double>(in,nnz));p[pass].em=device(read<double>(in,nnz));p[pass].be=device(read<double>(in,nnz));p[pass].ee=device(read<double>(in,nnz));
  p[pass].km=device(read<double>(in,n));p[pass].ke=device(read<double>(in,n));p[pass].om=device(read<double>(in,n));p[pass].oe=device(read<double>(in,n));
 }
 std::ifstream ledger(argv[2],std::ios::binary);auto d=read<int>(ledger,10);if(d[0]!=n||d[7]!=pass_nnz[0]||d[8]!=pass_nnz[1]||d[9]!=2)throw std::runtime_error("ledger/sampler shape mismatch");
 LedgerGraph g{};g.n=n;g.nnz=d[1];g.ne=d[2];g.levels=d[3];g.pass_nnz[0]=d[7];g.pass_nnz[1]=d[8];int nnz=g.nnz,ne=g.ne,levels=g.levels,updates=d[6];
 g.row=device(read<int>(ledger,n+1));g.col=device(read<int>(ledger,nnz));g.diag=device(read<int>(ledger,n));g.leveloffset=device(read<int>(ledger,levels+1));g.nodes=device(read<int>(ledger,n));
 g.loweroffset=device(read<int>(ledger,levels+1));g.lower=device(read<int>(ledger,d[4]));g.upperoffset=device(read<int>(ledger,levels+1));g.upper=device(read<int>(ledger,d[5]));
 g.lo_offset=device(read<int>(ledger,nnz+1));g.lo_src=device(read<int>(ledger,updates));g.lo_target=device(read<int>(ledger,updates));g.up_offset=device(read<int>(ledger,nnz+1));g.up_left=device(read<int>(ledger,updates));g.up_target=device(read<int>(ledger,updates));
 g.column_offset=device(read<int>(ledger,n+1));g.column_lower=device(read<int>(ledger,d[4]));g.pass_slot[0]=device(read<int>(ledger,d[7]));g.pass_slot[1]=device(read<int>(ledger,d[8]));auto edges=read<int2>(ledger,ne);g.edges=device(edges);g.edge_slots=device(read<int2>(ledger,ne));g.lu=device(read<double2>(ledger,nnz));g.weight=device(read<double2>(ledger,ne*2));auto expected=read<double>(ledger,ne*12);
 double *init=device(initial),*y,*z,*gradient,*flows;size_t size=size_t(n)*6*replicas,face_size=size_t(ne)*12*replicas;
 CUDA(cudaMalloc(&y,size*sizeof(double)));CUDA(cudaMalloc(&z,2*size*sizeof(double)));CUDA(cudaMalloc(&gradient,size_t(nnz)*6*sizeof(double)));CUDA(cudaMalloc(&flows,face_size*sizeof(double)));
 cudaEvent_t begin,end;CUDA(cudaEventCreate(&begin));CUDA(cudaEventCreate(&end));CUDA(cudaEventRecord(begin));
 if(cooperative){uint64_t seed=97531;for(int replica=0;replica<replicas;++replica){void* args[]={&n,&init,&p[0],&p[1],&y,&z,&seed,&replicas,&replica};CUDA(cudaLaunchCooperativeKernel((void*)sample_cooperative,32,128,args));}}
 else sample<<<replicas,128>>>(n,init,p[0],p[1],y,z,97531,true);
 CUDA(cudaEventRecord(end));CUDA(cudaEventSynchronize(end));float sampler_ms;CUDA(cudaEventElapsedTime(&sampler_ms,begin,end));
 CUDA(cudaEventRecord(begin));
 for(int replica=0;replica<replicas;++replica){CUDA(cudaMemset(gradient,0,size_t(nnz)*6*sizeof(double)));initialize_ledger<<<128,128>>>(g,p[0],p[1],z,replicas,replica,97531,gradient);void* args[]={&g,&gradient};CUDA(cudaLaunchCooperativeKernel((void*)reverse_ledger,32,128,args));physical_faces<<<(ne+127)/128,128>>>(g,gradient,flows+size_t(replica)*ne*12);}
 CUDA(cudaEventRecord(end));CUDA(cudaEventSynchronize(end));float ledger_ms;CUDA(cudaEventElapsedTime(&ledger_ms,begin,end));
 std::vector<double> values(size),traffic(face_size);CUDA(cudaMemcpy(values.data(),y,size*sizeof(double),cudaMemcpyDeviceToHost));CUDA(cudaMemcpy(traffic.data(),flows,face_size*sizeof(double),cudaMemcpyDeviceToHost));
 std::array<long double,6> before{};std::array<double,6> balance{},absolute{};for(int i=0;i<n;++i)for(int f=0;f<6;++f)before[f]+=initial[i*6+f];
 double local_relative=0.;int failures=0;std::vector<double> mean(ne*12),square(ne*12);
 for(int replica=0;replica<replicas;++replica){std::vector<long double> divergence(n*6);std::array<long double,6> after{};bool bad=false;
  for(int edge=0;edge<ne;++edge){auto ij=edges[edge];for(int f=0;f<6;++f){size_t base=size_t(replica)*ne*12+edge*12+f;double ab=traffic[base],ba=traffic[base+6];bad|=ab<0.||ba<0.||!std::isfinite(ab)||!std::isfinite(ba);long double net=(long double)ab-ba;divergence[ij.x*6+f]-=net;divergence[ij.y*6+f]+=net;}}
  for(int i=0;i<n;++i)for(int f=0;f<6;++f){double value=values[(size_t(replica)*n+i)*6+f],old=initial[i*6+f];after[f]+=value;bad|=value<0.||!std::isfinite(value)||((f==0||f==5)&&value==0.);double error=(double)fabsl((long double)value-old-divergence[i*6+f]);absolute[f]=std::max(absolute[f],error);double scale=std::max(old,value);if(scale>0)local_relative=std::max(local_relative,error/scale);else bad|=error!=0.;}
  for(int f=0;f<6;++f)balance[f]=std::max(balance[f],(double)(fabsl(after[f]-before[f])/std::max(fabsl(before[f]),1e-300L)));
  for(int k=0;k<ne*12;++k){double diff=traffic[size_t(replica)*ne*12+k]-expected[k];mean[k]+=diff;square[k]+=diff*diff;}
  failures+=bad;
 }
 double mean_error=0.,bound=0.;for(int k=0;k<ne*12;++k)if(expected[k]>0){double avg=mean[k]/replicas,sem=sqrt(std::max(0.,(square[k]-mean[k]*avg)/(replicas-1)/replicas));mean_error=std::max(mean_error,abs(avg)/expected[k]);bound=std::max(bound,(abs(avg)+4*sem)/expected[k]);}
 std::cout<<std::setprecision(17)<<"{\"scope\":\"CUDA stochastic endpoint plus original physical face ledger, frozen one-BE factors only; no coupled or Sik claim\",\"replicas\":"<<replicas<<",\"failures\":"<<failures<<",\"cooperative_sequential_replicas\":"<<(cooperative?"true":"false")<<",\"sampler_ms_for_all_replicas\":"<<sampler_ms<<",\"reverse_ledger_ms_per_replica\":"<<ledger_ms/replicas<<",\"max_node_divergence_relative\":"<<local_relative<<",\"max_node_divergence_absolute\":[";
 for(int f=0;f<6;++f)std::cout<<(f?",":"")<<absolute[f];std::cout<<"],\"max_global_balance_relative\":[";for(int f=0;f<6;++f)std::cout<<(f?",":"")<<balance[f];std::cout<<"],\"max_physical_face_mean_error_relative\":"<<mean_error<<",\"max_physical_face_mean_plus_4sem_relative\":"<<bound<<"}\n";
 return failures||local_relative>1e-8?2:0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
#endif
