// Explicit opt-in live global MC adapter. Included at global scope after the
// ordinary batched gas definitions. Reaction and surface-film operators remain
// the existing Strang stages; this replaces only gas-gas transport.
#include "runtime.hpp"
#define CUDA(call) do { auto global_adapter_status=(call); if(global_adapter_status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(global_adapter_status)); } while(0)
#include <filesystem>

namespace battery::batched_gas {
static __global__ void global_choose_interval(const __grid_constant__ ColoredWindow w,double remaining){
 auto grid=cooperative_groups::this_grid();int tid=blockIdx.x*blockDim.x+threadIdx.x,stride=gridDim.x*blockDim.x;__shared__ double shared[256];double limit=1e300;
 double transport=fmin(remaining,w.model.coupled_transport_interval_s);
 if(w.combustion.enabled)for(int i=tid;i<w.nodes;i+=stride)limit=fmin(limit,neighbourhood_reaction_step(i,w.initial,w.combustion.laws[i],w.settings,w.topology,w.channels,w.offsets,w.incidence,w.model,w.combustion.laws,transport,w.combustion.films));
 limit=average_reduce_min(grid,limit,shared,w.control);
 if(!tid){double desired=fmin(transport,mc_reaction_coupling_step(limit,transport,w.model.minimum_step_s));w.control->accepted_reaction_step=balanced_transport_step(remaining,desired,0.);}
}
}
namespace battery::global_endpoint_detail {
__global__ void export_channels(int ne,const double* total,const double* mechanical,const double* mixed,double mr,double cv,double reference,double duration,GasChannelState* channels,batched_gas::Proposal* proposals,kawasaki::Clock* clocks){
 int e=blockIdx.x*blockDim.x+threadIdx.x;if(e>=ne)return;double dm=(total[e*12]-total[e*12+6])*mr,de=(total[e*12+5]-total[e*12+11])*mr*cv*300.;auto& c=channels[e];
 c.mass_flow_kg_s+=dm/duration;c.transferred_kg+=dm;c.transferred_energy_j+=de-dm*cv*reference;c.transferred_chemical_j+=total[e*12+1]-total[e*12+7];c.transferred_oxidizer_kg+=total[e*12+2]-total[e*12+8];c.transferred_vapor_kg+=total[e*12+3]-total[e*12+9];c.transferred_latent_j+=total[e*12+4]-total[e*12+10];c.mixed_mass_kg+=mixed[e]*mr;
 batched_gas::Proposal p{};p.mass=(total[e*12]+total[e*12+6])*mr;p.signed_face_mass=p.sweep_face_mass=dm;p.rate=p.mass/duration;p.entrainment_flow_integral=mechanical[e]*mr;proposals[e]=p;clocks[e].batches++;if(p.mass>0.)clocks[e].events++;
}
__global__ void record_window(batched_gas::Control* control,unsigned intervals,unsigned long long iterations){if(threadIdx.x||blockIdx.x)return;control->reaction_intervals=intervals;control->finite_endpoint_iterations=iterations;}
}

namespace battery {
struct GlobalEndpointAdapter {
 std::unique_ptr<GlobalGasRuntime> runtime;
 std::uint64_t fingerprint=UINT64_C(1469598103934665603);
 int maximum_stages,strata;
 GlobalEndpointAdapter(const Scenario& scenario,const kawasaki::Settings& settings,const std::vector<kawasaki::Edge>& topology,const char* symbolic)
 :maximum_stages(scenario.gas_model.global_endpoint_max_stages),strata(scenario.gas_model.global_endpoint_strata){
  if(!symbolic||!*symbolic)throw std::runtime_error("Global endpoint requires an explicit topology-only symbolic bundle");
  if(maximum_stages<2||maximum_stages>256||(maximum_stages&(maximum_stages-1))||strata<16||strata>1000000)throw std::runtime_error("Invalid global endpoint numerical controls");
  const auto& model=scenario.gas_model;if(!(model.global_endpoint_accuracy_factor>0.)||model.global_endpoint_accuracy_factor>1.||!std::isfinite(model.global_endpoint_accuracy_factor))throw std::runtime_error("Global accuracy factor must be in (0,1]");if(model.directional_inertia||model.kinetic_angular_connectivity)throw std::runtime_error("Global endpoint is qualified only for the no-momentum-memory branch");
  std::filesystem::path metadata(symbolic);metadata.replace_extension(".json");std::ifstream description(metadata);nlohmann::json identity;description>>identity;
  if(identity.at("contains_physical_state").get<bool>()||identity.at("contains_material_parameters").get<bool>())throw std::runtime_error("Symbolic input contains unqualified state or material parameters");
  if(identity.at("node_ids").size()!=scenario.gas_compartments.size()||identity.at("channels").size()!=scenario.gas_channels.size())throw std::runtime_error("Global endpoint topology size mismatch");
  for(size_t i=0;i<scenario.gas_compartments.size();++i)if(identity.at("node_ids")[i]!=scenario.gas_compartments[i].id)throw std::runtime_error("Global endpoint node order mismatch");
  for(size_t e=0;e<scenario.gas_channels.size();++e){const auto& id=identity.at("channels")[e];const auto& ch=scenario.gas_channels[e];if(id.at("id")!=ch.id||id.at("a")!=ch.from||id.at("b")!=ch.to)throw std::runtime_error("Global endpoint channel order mismatch");}
  std::ifstream bytes(symbolic,std::ios::binary);char buffer[65536];while(bytes){bytes.read(buffer,sizeof(buffer));for(std::streamsize i=0;i<bytes.gcount();++i){fingerprint^=static_cast<unsigned char>(buffer[i]);fingerprint*=UINT64_C(1099511628211);}}
  runtime=std::make_unique<GlobalGasRuntime>(symbolic,settings,topology,model.mixing_diffusivity_m2_s,model.mixing_flow_fraction);
 }
 void advance(batched_gas::ColoredWindow w){
  int ne=w.edges;double duration=w.dt;if(w.dt.device){CUDA(cudaMemcpy(&duration,w.dt.device,sizeof(double),cudaMemcpyDeviceToHost));duration*=w.dt.scale;}if(!(duration>0.)||!std::isfinite(duration))throw std::runtime_error("Invalid live global transport interval");
  std::uint64_t epoch=0;CUDA(cudaMemcpy(&epoch,w.bank.epoch,sizeof(epoch),cudaMemcpyDeviceToHost));double elapsed=0.;unsigned intervals=0;unsigned long long iterations=0;
  while(elapsed<duration){if(++intervals>200000)throw std::runtime_error("Global transport reaction window cap");double remaining=duration-elapsed;void* choose_args[]={&w,&remaining};CUDA(cudaLaunchCooperativeKernel((void*)batched_gas::global_choose_interval,32,128,choose_args));double step;CUDA(cudaMemcpy(&step,&w.control->accepted_reaction_step,sizeof(double),cudaMemcpyDeviceToHost));if(!(step>0.)||elapsed+step==elapsed)throw std::runtime_error("Global reaction coupling made no progress");w.dt=DeviceScalar(step);
   void* args[]={&w};CUDA(cudaLaunchCooperativeKernel((void*)batched_gas::window_prepare,32,128,args));int bad,ready;CUDA(cudaMemcpy(&bad,w.error,sizeof(int),cudaMemcpyDeviceToHost));CUDA(cudaMemcpy(&ready,&w.control->single_window_prepared,sizeof(int),cudaMemcpyDeviceToHost));if(bad||!ready)throw std::runtime_error("Global reaction half-stage failed or changed window constraint");
   const auto result=runtime->advance(w.initial,w.next,w.topology,w.channels,step,maximum_stages,strata,w.model.global_endpoint_accuracy_factor,w.model.kawasaki_seed,epoch);iterations+=result.iterations;
   global_endpoint_detail::export_channels<<<(ne+127)/128,128>>>(ne,result.traffic,result.mechanical,result.mixed,result.mass_reference,w.settings.cv,w.model.reference_temperature_k,duration,w.channels,w.proposals,w.clocks);
   CUDA(cudaLaunchCooperativeKernel((void*)batched_gas::window_mixing,32,128,args));CUDA(cudaLaunchCooperativeKernel((void*)batched_gas::window_finish,32,128,args));CUDA(cudaMemcpy(&bad,w.error,sizeof(int),cudaMemcpyDeviceToHost));if(bad)throw std::runtime_error("Global endpoint post-transport reaction/film/ledger failure "+std::to_string(bad));
   ++epoch;CUDA(cudaMemcpy(const_cast<std::uint64_t*>(w.bank.epoch),&epoch,sizeof(epoch),cudaMemcpyHostToDevice));elapsed+=step;
  }
  global_endpoint_detail::record_window<<<1,1>>>(w.control,intervals,iterations);
 }
};
}

#undef CUDA
