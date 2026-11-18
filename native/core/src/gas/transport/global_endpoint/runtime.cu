#include "runtime.hpp"
#include "battery_native/simulation/state.hpp"
#define GLOBAL_ADAPTIVE_LINEAR
#define GLOBAL_CACHE_MEAN_MAPS
#define GLOBAL_ENDPOINT_NO_MAIN
#include "global_endpoint_runtime.cu"
#undef GLOBAL_ENDPOINT_NO_MAIN
#include "failure_dump.hpp"
namespace battery::global_endpoint_runtime_detail {
__global__ void import_nodes(gm::Gas gas,const int* permutation,const kawasaki::Node* original,double* payload,double* stock){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=gas.n)return;const auto& v=original[permutation[i]];double mr=gas.mass_reference,cv=gas.mixing->settings.cv;
 const_cast<double*>(gas.volume)[i]=v.volume/1e-6;const_cast<double*>(gas.capacity)[i]=v.solid_capacity/(mr*cv);
 payload[6*i]=stock[2*i]=v.mass/mr;payload[6*i+5]=stock[2*i+1]=v.energy/(mr*cv*300.);payload[6*i+1]=v.chemical;payload[6*i+2]=v.oxidizer;payload[6*i+3]=v.vapor;payload[6*i+4]=v.latent;
}
__global__ void import_channels(gm::Gas gas,const kawasaki::Edge* topology,const GasChannelState* channels){
 int e=blockIdx.x*blockDim.x+threadIdx.x;if(e>=gas.ne)return;auto v=topology[e];double area=channels[e].open?channels[e].effective_area_m2:0.;const_cast<double*>(gas.conductance)[e]=area*v.cd*v.stencil_weight/1e-6*sqrt(gas.mixing->settings.R*300./v.hydraulic_resistance_factor);
}
__global__ void export_nodes(gm::Gas gas,const int* permutation,const double* payload,const kawasaki::Node* initial,kawasaki::Node* next){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=gas.n)return;int original=permutation[i];auto v=initial[original];double mr=gas.mass_reference;v.mass=payload[6*i]*mr;v.energy=payload[6*i+5]*mr*gas.mixing->settings.cv*300.;v.chemical=payload[6*i+1];v.oxidizer=payload[6*i+2];v.vapor=payload[6*i+3];v.latent=payload[6*i+4];next[original]=v;
}
__global__ void collect_faces(gm::Gas gas,const double* z,const gm::Face* flux,const double2* weight,const double* traffic,double h,double* total,double* mechanical,double* mixed){
 int e=blockIdx.x*blockDim.x+threadIdx.x;if(e>=gas.ne)return;for(int k=0;k<12;++k)total[e*12+k]+=traffic[e*12+k];mechanical[e]+=h*flux[e].q;
 auto ij=gas.edges[e];double ma=exp(z[2*ij.x]),mb=exp(z[2*ij.y]);double qa=weight[2*e].x,qb=weight[2*e+1].x,c=flux[e].mixing;
 // Expected counterexchange is h*g in EACH direction. Its conditional path
 // count is obtained by splitting the same physical-edge derivative by rate.
 double ab=qa>0.?traffic[e*12]*h*c/(ma*qa):0.,ba=qb>0.?traffic[e*12+6]*h*c/(mb*qb):0.;mixed[e]+=.5*(ab+ba);
}
}
namespace battery {
namespace {global_endpoint_mixing::Law make_law(const kawasaki::Settings& s,double molecular,double entrainment){global_endpoint_mixing::Law v;v.settings=s;v.molecular=molecular;v.entrainment=entrainment;return v;}}
struct GlobalGasRuntime::Impl {
 LiveRuntime r;
 std::string symbolic_path;
 double *mean_payload,*actual_payload,*total_traffic,*mechanical,*mixed;
 Impl(const char* symbolic,const kawasaki::Settings& settings,const std::vector<kawasaki::Edge>& edges,double molecular,double entrainment):r(symbolic,make_law(settings,molecular,entrainment),edges),symbolic_path(symbolic){int n=r.gas.n,ne=r.gas.ne;mean_payload=r.allocate<double>(n*6);actual_payload=r.allocate<double>(n*6);total_traffic=r.allocate<double>(ne*12);mechanical=r.allocate<double>(ne);mixed=r.allocate<double>(ne);}
};
GlobalGasRuntime::GlobalGasRuntime(const char* symbolic,const kawasaki::Settings& settings,const std::vector<kawasaki::Edge>& edges,double molecular,double entrainment):impl_(std::make_unique<Impl>(symbolic,settings,edges,molecular,entrainment)){}
GlobalGasRuntime::~GlobalGasRuntime()=default;
const char* GlobalGasRuntime::method_revision(){
#if defined(GLOBAL_ADAPTIVE_LINEAR) && defined(GLOBAL_CACHE_MEAN_MAPS)
 return "global-be-lu-mc-adaptive-v3-k50-cached-linear";
#else
 return "global-be-lu-mc-adaptive-v2-k50-accuracy";
#endif
}
GlobalGasResult GlobalGasRuntime::advance(const kawasaki::Node* initial,kawasaki::Node* next,const kawasaki::Edge* topology,const GasChannelState* channels,double step,int maximum_stages,int strata,double accuracy,std::uint64_t seed,std::uint64_t epoch){
 auto& p=*impl_;auto& r=p.r;int n=r.gas.n,ne=r.gas.ne,iterations=r.total_iterations;r.strata=strata;r.accuracy_factor=accuracy;
 global_endpoint_runtime_detail::import_nodes<<<(n+127)/128,128>>>(r.gas,r.permutation_device,initial,r.payload,r.stock);global_endpoint_runtime_detail::import_channels<<<(ne+127)/128,128>>>(r.gas,topology,channels);CUDA(cudaMemcpy(p.actual_payload,r.payload,n*6*sizeof(double),cudaMemcpyDeviceToDevice));CUDA(cudaMemset(p.total_traffic,0,ne*12*sizeof(double)));CUDA(cudaMemset(p.mechanical,0,ne*sizeof(double)));CUDA(cudaMemset(p.mixed,0,ne*sizeof(double)));
 try {
 int stages=r.select_trajectory(step,maximum_stages);
 for(int stage=0;stage<stages;++stage){double h=step*(2.*stage+1.)/(double(stages)*stages);r.load_stage(stage);r.build_carriers(h);CUDA(cudaMemcpy(p.mean_payload,r.sampled,n*6*sizeof(double),cudaMemcpyDeviceToDevice));CUDA(cudaMemcpy(r.payload,p.actual_payload,n*6*sizeof(double),cudaMemcpyDeviceToDevice));std::uint64_t draw_seed=mc::mix(seed^UINT64_C(0x676c6f62616c6d63)^mc::mix(epoch)^mc::mix(uint64_t(stage)+1));r.sample_with_ledger(draw_seed);CUDA(cudaMemcpy(p.actual_payload,r.sampled,n*6*sizeof(double),cudaMemcpyDeviceToDevice));global_endpoint_runtime_detail::collect_faces<<<(ne+127)/128,128>>>(r.gas,r.z,r.flux,r.carrier_weights,r.face_traffic,h,p.total_traffic,p.mechanical,p.mixed);CUDA(cudaMemcpy(r.payload,p.mean_payload,n*6*sizeof(double),cudaMemcpyDeviceToDevice));endpoint_stock<<<(n+127)/128,128>>>(n,r.payload,r.stock);}
 global_endpoint_runtime_detail::export_nodes<<<(n+127)/128,128>>>(r.gas,r.permutation_device,p.actual_payload,initial,next);
 return {p.total_traffic,p.mechanical,p.mixed,r.gas.mass_reference,static_cast<unsigned long long>(r.total_iterations-iterations),stages};
 } catch (const std::exception& failure) {
  global_endpoint_failure::save(r,p.symbolic_path,step,maximum_stages,seed,epoch,failure);
  throw;
 }
}
}
