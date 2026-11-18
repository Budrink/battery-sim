// Isolated live-value runtime assembled from independently checked kernels.
// The symbolic bundle contains integer topology only, never a cached state.
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>
#include <chrono>
#include <string>
#include "global_mixing.hpp"
#define GLOBAL_ENDPOINT_LIBRARY
namespace runtime_mean {
#include "global_be.cu"
}
#undef CUDA
namespace runtime_mc {
#include "global_lu_face_ledger.cu"
}
#undef GLOBAL_ENDPOINT_LIBRARY
#undef CUDA
#define CUDA(call) do { auto endpoint_cuda_status=(call); if(endpoint_cuda_status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(endpoint_cuda_status)); } while(0)
namespace gm=runtime_mean;namespace mc=runtime_mc;namespace cg=cooperative_groups;
#ifndef GLOBAL_NEWTON_REFINEMENTS
#define GLOBAL_NEWTON_REFINEMENTS 2
#endif
#include "global_endpoint_dynamic.cuh"
struct EndpointNonlinearFailure : std::runtime_error {using std::runtime_error::runtime_error;};

struct LiveRuntime {
 std::vector<void*> allocations;
 gm::Graph graph{};gm::Gas gas{};mc::LedgerGraph ledger{};mc::Pass pass[2]{};
 std::vector<int> permutation,inverse,host_rows,host_cols;
 std::vector<int2> host_edges;
 const int *permutation_device,*inverse_device,*rowindex,*pass_slot[2],*column_offset[2],*column_order[2];
 gm::Block *matrix,*lu,*diagonal_inverse,*basis_left,*basis_right;
 double *rhs,*solution,*refinement_residual,*refinement_delta,*stock,*next_stock,*z,*trial,*newton_delta,*pressure_scale,*residual,*trial_residual,*norm;
 gm::Face *flux,*trial_flux,*jacobian;
 int* error;
 double2 *carrier_lu,*carrier_weights,*retention,*first_mean;
 double *payload,*sampled,*sample_current,*gradient,*face_traffic,*quantum;
 std::vector<double> host_volume,host_capacity;
 global_endpoint_mixing::Law physical_law;
 int strata=4096;
 double accuracy_factor=1.;
 int total_iterations=0,total_linear=0;
 int linear_fallbacks=0;
 struct BudgetAttempt {int stages;std::array<double,3> scaled_error;std::string failure;};
 std::vector<BudgetAttempt> budget_trace;
 double *trajectory=nullptr,*window_initial=nullptr,*coarse_payload=nullptr,*comparison=nullptr;
 double* carrier_cache=nullptr;size_t carrier_cache_stride=0;
 bool trajectory_ready=false;int loaded_stage=-1;
 std::vector<double> trajectory_intervals;
 int trajectory_capacity=0;
 template<class T>T* allocate(size_t count){T* p;CUDA(cudaMalloc(&p,count*sizeof(T)));allocations.push_back(p);return p;}
 template<class T>T* upload(const std::vector<T>& v){T* p=allocate<T>(v.size());CUDA(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));return p;}
 template<class T>std::vector<T> read(std::ifstream& in,size_t n){return gm::read<T>(in,n);}
 LiveRuntime(const char* symbolic,const char* metadata){load_symbolic(symbolic);load_metadata(metadata);allocate_work();}
 LiveRuntime(const char* symbolic,const global_endpoint_mixing::Law& law,const std::vector<battery::kawasaki::Edge>& topology){load_symbolic(symbolic);physical_law=law;install_properties(topology);allocate_work();}
 void load_symbolic(const char* symbolic){
  std::ifstream in(symbolic,std::ios::binary);auto h=read<int>(in,11);if(h[0]!=0x31455047)throw std::runtime_error("unknown symbolic format");
  const int n=h[1],ne=h[2],nnz=h[3],lower=h[4],updates=h[5],groups=h[6],ll=h[7],ul=h[8];graph.n=gas.n=ledger.n=n;gas.ne=ledger.ne=ne;graph.nnz=ledger.nnz=nnz;graph.levels[0]=ll;graph.levels[1]=ul;ledger.levels=ll;
  host_rows=read<int>(in,n+1);host_cols=read<int>(in,nnz);graph.row=ledger.row=upload(host_rows);graph.col=ledger.col=upload(host_cols);graph.diag=ledger.diag=upload(read<int>(in,n));
  graph.lower=ledger.lower=upload(read<int>(in,lower));graph.lower_offset=ledger.loweroffset=upload(read<int>(in,ll+1));graph.left=upload(read<int>(in,updates));graph.src=upload(read<int>(in,updates));graph.group_start=upload(read<int>(in,groups+1));graph.group_target=upload(read<int>(in,groups));graph.group_levels=upload(read<int>(in,ll+1));
  graph.level_offset[0]=ledger.leveloffset=upload(read<int>(in,ll+1));graph.nodes[0]=ledger.nodes=upload(read<int>(in,n));graph.level_offset[1]=upload(read<int>(in,ul+1));graph.nodes[1]=upload(read<int>(in,n));
  permutation=read<int>(in,n);inverse=read<int>(in,n);permutation_device=upload(permutation);inverse_device=upload(inverse);
  host_edges=read<int2>(in,ne);gas.edges=ledger.edges=upload(host_edges);gas.offset=upload(read<int>(in,n+1));gas.adj=upload(read<int3>(in,ne*2));
  for(int direction=0;direction<2;++direction){int nz=h[9+direction];ledger.pass_nnz[direction]=nz;pass[direction].levels=direction?ul:ll;pass[direction].offset=graph.level_offset[direction];pass[direction].nodes=graph.nodes[direction];
   pass[direction].row=upload(read<int>(in,n+1));pass[direction].donor=upload(read<int>(in,nz));auto slots=read<int>(in,nz);pass_slot[direction]=ledger.pass_slot[direction]=upload(slots);column_offset[direction]=upload(read<int>(in,n+1));auto order=read<int>(in,nz);column_order[direction]=upload(order);
   if(!direction){std::vector<int> column_slots(nz);for(int i=0;i<nz;++i)column_slots[i]=slots[order[i]];ledger.column_offset=column_offset[0];ledger.column_lower=upload(column_slots);}
   pass[direction].bm=allocate<double>(nz);pass[direction].em=allocate<double>(nz);pass[direction].be=allocate<double>(nz);pass[direction].ee=allocate<double>(nz);pass[direction].km=allocate<double>(n);pass[direction].ke=allocate<double>(n);pass[direction].om=allocate<double>(n);pass[direction].oe=allocate<double>(n);
  }
  ledger.lo_offset=upload(read<int>(in,nnz+1));ledger.lo_src=upload(read<int>(in,updates));ledger.lo_target=upload(read<int>(in,updates));ledger.up_offset=upload(read<int>(in,nnz+1));ledger.up_left=upload(read<int>(in,updates));ledger.up_target=upload(read<int>(in,updates));ledger.upperoffset=upload(read<int>(in,ll+1));ledger.upper=upload(read<int>(in,h[10]));ledger.edge_slots=upload(read<int2>(in,ne));
  std::vector<int> row_for_slot(nnz);for(int i=0;i<n;++i)for(int k=host_rows[i];k<host_rows[i+1];++k)row_for_slot[k]=i;rowindex=upload(row_for_slot);
 }
 void load_metadata(const char* metadata){
  int n=gas.n,ne=gas.ne;
  std::ifstream properties(metadata,std::ios::binary);auto mh=read<int>(properties,5);if(mh[0]!=1||mh[1]!=n||mh[2]!=ne||mh[3]!=sizeof(battery::kawasaki::Settings)||mh[4]!=sizeof(battery::kawasaki::Edge))throw std::runtime_error("physical metadata shape/ABI mismatch");
  auto coefficients=read<double>(properties,2);physical_law.molecular=coefficients[0];physical_law.entrainment=coefficients[1];physical_law.settings=read<battery::kawasaki::Settings>(properties,1)[0];auto topology=read<battery::kawasaki::Edge>(properties,ne);
  install_properties(topology);
 }
 void install_properties(const std::vector<battery::kawasaki::Edge>& topology){
  int n=gas.n,ne=gas.ne;if(topology.size()!=size_t(ne))throw std::runtime_error("physical topology dimensions differ");
  if(physical_law.settings.mixing_connectivity.radiation_coefficient_w_per_k4!=0.)throw std::runtime_error("radiative mixing branch not qualified");
  for(int e=0;e<ne;++e)if(inverse[topology[e].a]!=host_edges[e].x||inverse[topology[e].b]!=host_edges[e].y)throw std::runtime_error("physical/symbolic topology mismatch");
  gas.mixing=upload(std::vector<global_endpoint_mixing::Law>{physical_law});gas.physical_edges=upload(topology);gas.cv_r=physical_law.settings.cv/physical_law.settings.R;gas.mass_reference=101325e-6/(physical_law.settings.R*300.);
 }
 void allocate_work(){
  int n=gas.n,ne=gas.ne,nnz=graph.nnz;
  gas.volume=allocate<double>(n);gas.capacity=allocate<double>(n);gas.conductance=allocate<double>(ne);
  matrix=allocate<gm::Block>(nnz);lu=allocate<gm::Block>(nnz);diagonal_inverse=allocate<gm::Block>(n);basis_left=allocate<gm::Block>(n);basis_right=allocate<gm::Block>(n);
  rhs=allocate<double>(2*n);solution=allocate<double>(2*n);refinement_residual=allocate<double>(2*n);refinement_delta=allocate<double>(2*n);stock=allocate<double>(2*n);next_stock=allocate<double>(2*n);
  z=allocate<double>(2*n+ne);trial=allocate<double>(2*n+ne);newton_delta=allocate<double>(2*n+ne);pressure_scale=allocate<double>(ne);residual=allocate<double>(2*n);trial_residual=allocate<double>(2*n);norm=allocate<double>(1);error=allocate<int>(1);
  flux=allocate<gm::Face>(ne);trial_flux=allocate<gm::Face>(ne);jacobian=allocate<gm::Face>(ne);
  carrier_lu=allocate<double2>(nnz);ledger.lu=carrier_lu;carrier_weights=allocate<double2>(ne*2);ledger.weight=carrier_weights;retention=allocate<double2>(n);first_mean=allocate<double2>(n);
  payload=allocate<double>(n*6);sampled=allocate<double>(n*6);sample_current=allocate<double>(n*12);gradient=allocate<double>(nnz*6);face_traffic=allocate<double>(ne*12);quantum=allocate<double>(2);
 }
 ~LiveRuntime(){for(void* p:allocations)cudaFree(p);}
 void import_frozen_input(const char* input,const std::vector<double>& physical_payload){
  std::ifstream in(input,std::ios::binary);auto h=read<int>(in,2);double cv_r=read<double>(in,1)[0];if(h[0]!=gas.n||h[1]!=gas.ne||std::abs(cv_r-gas.cv_r)>1e-12)throw std::runtime_error("frozen input dimensions/constants mismatch");
  auto edges=read<int2>(in,gas.ne);for(int e=0;e<gas.ne;++e)if(edges[e].x!=host_edges[e].x||edges[e].y!=host_edges[e].y)throw std::runtime_error("frozen topology mismatch");read<int>(in,gas.n+1);read<int3>(in,2*gas.ne);auto perm=read<int>(in,gas.n);if(perm!=permutation)throw std::runtime_error("permutation mismatch");
  host_volume=read<double>(in,gas.n);host_capacity=read<double>(in,gas.n);auto k=read<double>(in,gas.ne),state=read<double>(in,2*gas.n);
  CUDA(cudaMemcpy((void*)gas.volume,host_volume.data(),gas.n*sizeof(double),cudaMemcpyHostToDevice));CUDA(cudaMemcpy((void*)gas.capacity,host_capacity.data(),gas.n*sizeof(double),cudaMemcpyHostToDevice));CUDA(cudaMemcpy((void*)gas.conductance,k.data(),gas.ne*sizeof(double),cudaMemcpyHostToDevice));CUDA(cudaMemcpy(stock,state.data(),2*gas.n*sizeof(double),cudaMemcpyHostToDevice));
  if(physical_payload.size()!=size_t(gas.n)*6)throw std::runtime_error("payload size mismatch");std::vector<double> x(gas.n*6);
  for(int i=0;i<gas.n;++i){for(int f=0;f<6;++f)x[i*6+f]=physical_payload[permutation[i]*6+f];x[i*6]=state[2*i];x[i*6+5]=state[2*i+1];}
  CUDA(cudaMemcpy(payload,x.data(),x.size()*sizeof(double),cudaMemcpyHostToDevice));
 }
 void factor(int refinements){
  void* args[]={&graph,&matrix,&lu,&diagonal_inverse,&rhs,&solution};CUDA(cudaLaunchCooperativeKernel((void*)gm::factor_solve,32,128,args));
  void* refine_args[]={&graph,&matrix,&lu,&diagonal_inverse,&rhs,&solution,&refinement_residual,&refinement_delta};for(int k=0;k<refinements;++k)CUDA(cudaLaunchCooperativeKernel((void*)gm::refine,32,128,refine_args));
 }
 double evaluate(const double* state,gm::Face* f,double* r,double h){
  CUDA(cudaMemset(norm,0,sizeof(double)));gm::faces<false><<<(gas.ne+127)/128,128>>>(gas,state,pressure_scale,f,norm);gm::residual_nodes<<<(gas.n+127)/128,128>>>(gas,state,stock,f,h,r,norm);double value;CUDA(cudaMemcpy(&value,norm,sizeof(double),cudaMemcpyDeviceToHost));return value;
 }
 void solve_mean(double h){
  loaded_stage=-1;
#ifdef GLOBAL_ADAPTIVE_LINEAR
  try{solve_mean_impl(h,0);}catch(const EndpointNonlinearFailure&){++linear_fallbacks;solve_mean_impl(h,2);}
#else
  solve_mean_impl(h,GLOBAL_NEWTON_REFINEMENTS);
#endif
 }
 void solve_mean_impl(double h,int linear_refinements){
  const int n=gas.n,ne=gas.ne,size=2*n+ne;gm::initialize_nodes<<<(2*n+127)/128,128>>>(gas,stock,z);
  gm::initialize_faces<<<(ne+127)/128,128>>>(gas,z,pressure_scale);
  double value=evaluate(z,flux,residual,h);int iteration=0;
  for(;iteration<60&&value>=2e-10;++iteration){
   CUDA(cudaMemset(norm,0,sizeof(double)));gm::faces<true><<<(ne+127)/128,128>>>(gas,z,pressure_scale,jacobian,norm);gm::basis<<<(n+127)/128,128>>>(gas,z,stock,basis_left,basis_right);bool accepted=false;
   for(double damping:{0.,1e-8,1e-6,1e-4,1e-2,1.}){
    CUDA(cudaMemset(error,0,sizeof(int)));CUDA(cudaMemset(matrix,0,graph.nnz*sizeof(gm::Block)));gm::assemble<<<(n+127)/128,128>>>(gas,graph,z,stock,jacobian,residual,pressure_scale,h,damping,matrix,rhs,basis_left,basis_right,error);int bad;CUDA(cudaMemcpy(&bad,error,sizeof(int),cudaMemcpyDeviceToHost));if(bad)continue;
    factor(linear_refinements);++total_linear;CUDA(cudaMemset(norm,0,sizeof(double)));gm::delta_nodes<<<(n+127)/128,128>>>(gas,basis_right,solution,newton_delta,norm);gm::delta_faces<<<(ne+127)/128,128>>>(gas,jacobian,pressure_scale,damping,newton_delta);double maxdu;CUDA(cudaMemcpy(&maxdu,norm,sizeof(double),cudaMemcpyDeviceToHost));if(!std::isfinite(maxdu))continue;double alpha=std::min(1.,2./std::max(2.,maxdu));
    for(int search=0;search<24;++search){gm::trial_coordinates<<<(size+127)/128,128>>>(size,z,newton_delta,alpha,trial);double next=evaluate(trial,trial_flux,trial_residual,h);if(next<value*(1.-1e-4*alpha)){std::swap(z,trial);std::swap(flux,trial_flux);std::swap(residual,trial_residual);value=next;accepted=true;break;}alpha*=.5;}
    if(accepted)break;
   }
   if(!accepted)throw EndpointNonlinearFailure("live nonlinear line search failed: iteration "+std::to_string(iteration)+", residual "+std::to_string(value));
  }
  if(value>=2e-10)throw EndpointNonlinearFailure("live nonlinear iteration cap");
  CUDA(cudaMemset(error,0,sizeof(int)));CUDA(cudaMemset(norm,0,sizeof(double)));gm::reconstruct<<<(std::max(n,ne)+127)/128,128>>>(gas,z,stock,flux,h,next_stock,norm,error);int bad;CUDA(cudaMemcpy(&bad,error,sizeof(int),cudaMemcpyDeviceToHost));if(bad)throw EndpointNonlinearFailure("live nonpositive mean reconstruction");total_iterations+=iteration;
 }
 void build_carriers(double h,bool sampling=true){
  int n=gas.n,ne=gas.ne;CUDA(cudaMemset(error,0,sizeof(int)));bool reuse=carrier_cache&&trajectory_ready&&loaded_stage>=0;
  if(reuse){if(h!=trajectory_intervals.at(loaded_stage))throw std::runtime_error("Cached current-window map interval mismatch");copy_carrier_cache(loaded_stage,false);}
  else{CUDA(cudaMemset(matrix,0,graph.nnz*sizeof(gm::Block)));endpoint_weights<<<(ne+127)/128,128>>>(gas,z,flux,h,carrier_weights);endpoint_matrix<<<(n+127)/128,128>>>(gas,graph,carrier_weights,stock,matrix,rhs);factor(0);endpoint_lu<<<(graph.nnz+127)/128,128>>>(graph,lu,rowindex,carrier_lu,error);}
  for(int d=0;d<2;++d)endpoint_cdf<<<(n+127)/128,128>>>(n,d,pass[d],column_offset[d],column_order[d],pass_slot[d],rowindex,graph.diag,carrier_lu,retention,error);
  if(!reuse){void* args[]={&n,&payload,&pass[0],&pass[1],&sampled,&sample_current};CUDA(cudaLaunchCooperativeKernel((void*)endpoint_mean,32,128,args));}
  if(sampling){double infinity[2]={INFINITY,INFINITY};CUDA(cudaMemcpy(quantum,infinity,sizeof(infinity),cudaMemcpyHostToDevice));endpoint_quantum<<<(n+127)/128,128>>>(n,payload,sampled,sample_current,pass[0],strata,quantum,error);endpoint_counts<<<(n+127)/128,128>>>(n,sample_current,pass[0],pass[1],strata,quantum,error);}
  int bad;CUDA(cudaMemcpy(&bad,error,sizeof(int),cudaMemcpyDeviceToHost));if(bad){
   std::string detail;
   if(sampling){for(int d=0;d<2;++d)for(int c=0;c<2;++c){std::vector<double> counts(n),out(n);CUDA(cudaMemcpy(counts.data(),c?pass[d].ke:pass[d].km,n*sizeof(double),cudaMemcpyDeviceToHost));CUDA(cudaMemcpy(out.data(),c?pass[d].oe:pass[d].om,n*sizeof(double),cudaMemcpyDeviceToHost));double maximum=0.,minimum=INFINITY;for(int i=0;i<n;++i){maximum=std::max(maximum,counts[i]);minimum=std::min(minimum,counts[i]*(1.-out[i]));}detail+=" pass"+std::to_string(d)+" carrier"+std::to_string(c)+" maxK="+std::to_string(maximum)+" minRetained="+std::to_string(minimum);}}
   throw std::runtime_error("live positive carrier/CDF failure code "+std::to_string(bad)+detail);
  }
 }
 void copy_carrier_cache(int stage,bool store){
  double* target=carrier_cache+size_t(stage)*carrier_cache_stride;
  auto copy=[&](void* live,size_t doubles){if(store)CUDA(cudaMemcpy(target,live,doubles*sizeof(double),cudaMemcpyDeviceToDevice));else CUDA(cudaMemcpy(live,target,doubles*sizeof(double),cudaMemcpyDeviceToDevice));target+=doubles;};
  copy(carrier_lu,size_t(graph.nnz)*2);copy(carrier_weights,size_t(gas.ne)*4);copy(sample_current,size_t(gas.n)*12);copy(sampled,size_t(gas.n)*6);
 }
 void sample_with_ledger(uint64_t seed){
  int n=gas.n,replicas=1,replica=0;void* args[]={&n,&payload,&pass[0],&pass[1],&sampled,&sample_current,&seed,&replicas,&replica};CUDA(cudaLaunchCooperativeKernel((void*)mc::sample_cooperative,32,128,args));
  CUDA(cudaMemset(gradient,0,size_t(graph.nnz)*6*sizeof(double)));mc::initialize_ledger<<<128,128>>>(ledger,pass[0],pass[1],sample_current,1,0,seed,gradient);void* reverse_args[]={&ledger,&gradient};CUDA(cudaLaunchCooperativeKernel((void*)mc::reverse_ledger,32,128,reverse_args));mc::physical_faces<<<(gas.ne+127)/128,128>>>(ledger,gradient,face_traffic);
 }
 int select_trajectory(double dt,int maximum_stages=256){
  int n=gas.n,size=2*n+gas.ne;if(trajectory_capacity<maximum_stages){if(trajectory)throw std::runtime_error("cannot grow an active trajectory allocation");trajectory=allocate<double>(size_t(size)*maximum_stages);trajectory_capacity=maximum_stages;window_initial=allocate<double>(n*6);coarse_payload=allocate<double>(n*6);comparison=allocate<double>(3);trajectory_intervals.resize(maximum_stages);
#ifdef GLOBAL_CACHE_MEAN_MAPS
   carrier_cache_stride=size_t(graph.nnz)*2+size_t(gas.ne)*4+size_t(n)*18;size_t free_bytes,total_bytes;CUDA(cudaMemGetInfo(&free_bytes,&total_bytes));size_t bytes=carrier_cache_stride*maximum_stages*sizeof(double);if(free_bytes>bytes+size_t(256)*1024*1024)carrier_cache=allocate<double>(carrier_cache_stride*maximum_stages);
#endif
  }
  CUDA(cudaMemcpy(window_initial,payload,n*6*sizeof(double),cudaMemcpyDeviceToDevice));budget_trace.clear();bool coarse_valid=false;trajectory_ready=false;loaded_stage=-1;
  for(int stages=1;stages<=maximum_stages;stages*=2){
   CUDA(cudaMemcpy(payload,window_initial,n*6*sizeof(double),cudaMemcpyDeviceToDevice));endpoint_stock<<<(n+127)/128,128>>>(n,payload,stock);
   try{for(int stage=0;stage<stages;++stage){double h=dt*(2.*stage+1.)/(double(stages)*stages);solve_mean(h);CUDA(cudaMemcpy(trajectory+size_t(stage)*size,z,size*sizeof(double),cudaMemcpyDeviceToDevice));build_carriers(h,false);trajectory_intervals[stage]=h;if(carrier_cache)copy_carrier_cache(stage,true);CUDA(cudaMemcpy(payload,sampled,n*6*sizeof(double),cudaMemcpyDeviceToDevice));endpoint_stock<<<(n+127)/128,128>>>(n,payload,stock);}}
   catch(const EndpointNonlinearFailure& failure){budget_trace.push_back({stages,{},failure.what()});std::cerr<<"rejected internal trajectory budget "<<stages<<": "<<failure.what()<<"\n";coarse_valid=false;continue;}
   std::array<double,3> difference{};
   if(coarse_valid){CUDA(cudaMemset(comparison,0,3*sizeof(double)));endpoint_compare<<<(n+127)/128,128>>>(gas,coarse_payload,payload,accuracy_factor,comparison);CUDA(cudaMemcpy(difference.data(),comparison,3*sizeof(double),cudaMemcpyDeviceToHost));}
   budget_trace.push_back({stages,difference});
   if(coarse_valid&&std::max({difference[0],difference[1],difference[2]})<=1.){CUDA(cudaMemcpy(payload,window_initial,n*6*sizeof(double),cudaMemcpyDeviceToDevice));endpoint_stock<<<(n+127)/128,128>>>(n,payload,stock);trajectory_ready=true;return stages;}
   CUDA(cudaMemcpy(coarse_payload,payload,n*6*sizeof(double),cudaMemcpyDeviceToDevice));coarse_valid=true;
  }
  throw std::runtime_error("internal trajectory convergence budget exhausted; physical interval unchanged");
 }
 void load_stage(int stage){
  int size=2*gas.n+gas.ne;CUDA(cudaMemcpy(z,trajectory+size_t(stage)*size,size*sizeof(double),cudaMemcpyDeviceToDevice));CUDA(cudaMemset(norm,0,sizeof(double)));gm::faces<false><<<(gas.ne+127)/128,128>>>(gas,z,pressure_scale,flux,norm);loaded_stage=stage;
 }
};

#ifndef GLOBAL_ENDPOINT_NO_MAIN
int main(int argc,char** argv)try{
 if(argc!=9)throw std::runtime_error("usage: global-endpoint-runtime SYMBOLIC METADATA GAS_INPUT PAYLOAD_RAW DT REPLICAS OUTPUT_RAW STRATA");
 if(std::ifstream(argv[7]).good())throw std::runtime_error("output exists; preserve previous replay");
 int replicas=std::stoi(argv[6]);double dt=std::stod(argv[5]);if(replicas<2||!(dt>0.))throw std::runtime_error("invalid replay dimensions");
 size_t free_before,total_memory;CUDA(cudaMemGetInfo(&free_before,&total_memory));auto begin=std::chrono::steady_clock::now();LiveRuntime r(argv[1],argv[2]);r.strata=std::stoi(argv[8]);if(r.strata<1)throw std::runtime_error("positive strata required");
 int n=r.gas.n,ne=r.gas.ne;std::ifstream input(argv[4],std::ios::binary);r.import_frozen_input(argv[3],r.read<double>(input,size_t(n)*6));
 auto readback=[&](double* p,size_t count){std::vector<double> out(count);CUDA(cudaMemcpy(out.data(),p,count*sizeof(double),cudaMemcpyDeviceToHost));return out;};
 auto initial=readback(r.payload,n*6);auto start=std::chrono::steady_clock::now();r.solve_mean(dt);CUDA(cudaDeviceSynchronize());auto solved=std::chrono::steady_clock::now();r.build_carriers(dt);CUDA(cudaDeviceSynchronize());auto factored=std::chrono::steady_clock::now();
 auto mean=readback(r.sampled,n*6),coordinates=readback(r.z,2*n+ne);std::vector<double2> weights(ne*2);CUDA(cudaMemcpy(weights.data(),r.carrier_weights,ne*2*sizeof(double2),cudaMemcpyDeviceToHost));
 double endpoint_difference=0.;for(int i=0;i<n;++i)for(int c=0;c<2;++c)endpoint_difference=std::max(endpoint_difference,std::abs(mean[i*6+(c?5:0)]/std::exp(coordinates[2*i+c])-1.));
 std::array<long double,6> before{};for(int i=0;i<n;++i)for(int f=0;f<6;++f)before[f]+=initial[i*6+f];
 std::array<double,6> balance{},absolute{};std::vector<double> mean_error(n*6),mean_square(n*6),face_error(ne*12),face_square(ne*12);double local_relative=0.;int failures=0;
 std::ofstream out(argv[7],std::ios::binary);int header[3]={n,ne,replicas};out.write((char*)header,sizeof(header));out.write((char*)r.permutation.data(),n*sizeof(int));out.write((char*)mean.data(),n*6*sizeof(double));
 double sampling_s=0.;for(int rep=0;rep<replicas;++rep){auto t0=std::chrono::steady_clock::now();r.sample_with_ledger(97531+rep);CUDA(cudaDeviceSynchronize());sampling_s+=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();auto values=readback(r.sampled,n*6),flows=readback(r.face_traffic,ne*12);
  out.write((char*)values.data(),values.size()*sizeof(double));out.write((char*)flows.data(),flows.size()*sizeof(double));std::array<long double,6> after{};std::vector<long double> divergence(n*6);bool bad=false;
  for(int edge=0;edge<ne;++edge){auto ij=r.host_edges[edge];for(int f=0;f<6;++f){double ab=flows[edge*12+f],ba=flows[edge*12+6+f];bad|=ab<0.||ba<0.||!std::isfinite(ab)||!std::isfinite(ba);long double net=(long double)ab-ba;divergence[ij.x*6+f]-=net;divergence[ij.y*6+f]+=net;
    for(int d=0;d<2;++d){int donor=d?ij.y:ij.x,k=edge*12+d*6+f;double2 weight=weights[2*edge+d];double target=(f==5?weight.y:weight.x)*mean[donor*6+f],diff=flows[k]-target;face_error[k]+=diff;face_square[k]+=diff*diff;}
   }}
  for(int i=0;i<n;++i)for(int f=0;f<6;++f){int k=i*6+f;double value=values[k],old=initial[k];after[f]+=value;bad|=value<0.||!std::isfinite(value)||((f==0||f==5)&&value==0.);double error=(double)fabsl((long double)value-old-divergence[k]);absolute[f]=std::max(absolute[f],error);double scale=std::max(old,value);if(scale>0.)local_relative=std::max(local_relative,error/scale);else bad|=error!=0.;double diff=value-mean[k];mean_error[k]+=diff;mean_square[k]+=diff*diff;}
  for(int f=0;f<6;++f)balance[f]=std::max(balance[f],(double)(fabsl(after[f]-before[f])/std::max(fabsl(before[f]),1e-300L)));failures+=bad;
 }
 if(!out)throw std::runtime_error("replay archive write failed");out.close();double bound=0.,face_bound=0.;
 auto sem_bound=[&](double error,double square,double target){if(target==0.)return error==0.&&square==0.?0.:INFINITY;double avg=error/replicas,sem=std::sqrt(std::max(0.,(square-error*avg)/(replicas-1)/replicas));return (std::abs(avg)+4*sem)/target;};
 for(int k=0;k<n*6;++k)bound=std::max(bound,sem_bound(mean_error[k],mean_square[k],mean[k]));
 for(int edge=0;edge<ne;++edge)for(int d=0;d<2;++d)for(int f=0;f<6;++f){int donor=d?r.host_edges[edge].y:r.host_edges[edge].x,k=edge*12+d*6+f;double2 w=weights[edge*2+d];face_bound=std::max(face_bound,sem_bound(face_error[k],face_square[k],(f==5?w.y:w.x)*mean[donor*6+f]));}
 size_t free_after;CUDA(cudaMemGetInfo(&free_after,&total_memory));std::cout<<std::setprecision(17)<<"{\"scope\":\"live all-CUDA one-BE mean, positive stochastic endpoint and original physical-face ledger; frozen geometry, no coupled/Sik/time-refinement claim\",\"nodes\":"<<n<<",\"edges\":"<<ne<<",\"dt\":"<<dt<<",\"replicas\":"<<replicas<<",\"strata\":"<<r.strata<<",\"failures\":"<<failures<<",\"iterations\":"<<r.total_iterations<<",\"linear_solves\":"<<r.total_linear<<",\"initialize_s\":"<<std::chrono::duration<double>(start-begin).count()<<",\"nonlinear_mean_s\":"<<std::chrono::duration<double>(solved-start).count()<<",\"carrier_setup_s\":"<<std::chrono::duration<double>(factored-solved).count()<<",\"sample_plus_physical_ledger_s_per_replica\":"<<sampling_s/replicas<<",\"gpu_memory_bytes\":"<<free_before-free_after<<",\"carrier_vs_nonlinear_endpoint_relative\":"<<endpoint_difference<<",\"max_node_divergence_relative\":"<<local_relative<<",\"max_node_divergence_absolute\":[";
 for(int f=0;f<6;++f)std::cout<<(f?",":"")<<absolute[f];std::cout<<"],\"max_global_balance_relative\":[";for(int f=0;f<6;++f)std::cout<<(f?",":"")<<balance[f];std::cout<<"],\"max_endpoint_mean_plus_4sem_relative\":"<<bound<<",\"max_face_mean_plus_4sem_relative\":"<<face_bound<<"}\n";
 return failures||local_relative>1e-8||endpoint_difference>1e-8||bound>.01||face_bound>.01?2:0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
#endif
