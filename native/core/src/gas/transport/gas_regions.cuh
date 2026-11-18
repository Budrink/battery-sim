#pragma once
#include "gas_regions_types.cuh"
#include "battery_native/gas/transport/region_packets.hpp"
#include "region_planner.cuh"
#include "battery_native/gas/transport/region_endpoint_packets.hpp"
#include "battery_native/gas/transport/finite_endpoint_transfer.hpp"
namespace battery::batched_gas {
__device__ inline kg::Node region_total(int g,RegionView r,const kg::Node* fine,const kg::Settings& s){
 if(r.finite_stages){kg::Node nodes[8];int begin=r.offsets[g],n=r.offsets[g+1]-begin;
  for(int i=0;i<n;++i)nodes[i]=fine[r.members[begin+i]];
  return gas_region::endpoint_total(n,nodes,s);
 }
 kg::Node total{};double mt=0.;
 for(int j=r.offsets[g];j<r.offsets[g+1];++j){const auto& a=fine[r.members[j]];
  total.mass+=a.mass;total.volume+=a.volume;total.solid_capacity+=a.solid_capacity;
  total.chemical+=a.chemical;total.oxidizer+=a.oxidizer;total.vapor+=a.vapor;total.latent+=a.latent;
  mt+=a.mass*kg::temperature(a,s);
 }
 total.energy=(total.solid_capacity+s.cv*total.mass)*mt/total.mass;
 if(r.offsets[g+1]-r.offsets[g]==1)total=fine[r.members[r.offsets[g]]];
 return total;
}
__device__ inline bool region_packet(int g,RegionView r,const double* q,const kg::Settings& s){
 if(q[0]==0.){for(int f=1;f<6;++f)if(q[f]!=0.)return false;return true;}
 kg::Node old[8],out[8];int begin=r.offsets[g],n=r.offsets[g+1]-begin;
 for(int i=0;i<n;++i)old[i]=r.fine_next[r.members[begin+i]];
 if(!gas_region::packet(n,old,q,s,out))return false;
 for(int i=0;i<n;++i)r.fine_next[r.members[begin+i]]=out[i];
 r.next[g]=region_total(g,r,r.fine_next,s);return true;
}
__device__ inline void region_ledger(GasChannelState& c,const double* q,double duration,double reference){
 c.transferred_kg+=q[0];c.mass_flow_kg_s+=q[0]/duration;
 c.transferred_energy_j+=q[1]-q[0]*reference;
 c.transferred_chemical_j+=q[2];c.transferred_oxidizer_kg+=q[3];
 c.transferred_vapor_kg+=q[4];c.transferred_latent_j+=q[5];
}
#include "region_finite_pair.cuh"
#include "free_parcel.cuh"
// Optional ordering ablation. Mix on the ORIGINAL physical cut faces after
// each coarse pair visit. Record the zero-net-mass transfer before routing;
// refresh proxies from actual fine inventories, never average their pressure.
__device__ inline void region_mix_bundle(int b,RegionView r,const kg::Edge* edges,
 Proposal* proposals,GasChannelState* channels,const kg::Settings& settings,
 const GasModel& model,double dt){
 int ga=r.topology[b].a,gb=r.topology[b].b;
 bool coarse=r.plans[ga].merged&&r.plans[gb].merged;
 double sum=r.channels[b].effective_area_m2;
 for(int j=r.face_offsets[b];j<r.face_offsets[b+1];++j){int e=r.faces[j];auto edge=edges[e];
  edge.area=channels[e].open?channels[e].effective_area_m2:0.;
  if(!(edge.area>0.&&edge.cd>0.))continue;
  double integral=coarse?(sum>0.?r.proposals[b].entrainment_flow_integral*r.face_weight[e]/sum:0.):proposals[e].entrainment_flow_integral;
  const auto before=channels[e];
  local_pair_mixing(r.fine_next[edge.a],r.fine_next[edge.b],edge,channels[e],settings,model,dt,integral/dt);
  const auto& after=channels[e];
  r.fine_flux[6*e+1]+=after.transferred_energy_j-before.transferred_energy_j;
  r.fine_flux[6*e+2]+=after.transferred_chemical_j-before.transferred_chemical_j;
  r.fine_flux[6*e+3]+=after.transferred_oxidizer_kg-before.transferred_oxidizer_kg;
  r.fine_flux[6*e+4]+=after.transferred_vapor_kg-before.transferred_vapor_kg;
  r.fine_flux[6*e+5]+=after.transferred_latent_j-before.transferred_latent_j;
 }
 r.next[ga]=region_total(ga,r,r.fine_next,settings);r.next[gb]=region_total(gb,r,r.fine_next,settings);
}
// Hybrid exchange: coarse parcels update fine inventories conservatively;
// then fine internal MC evolves the retained local pressures. No P projection.
__device__ __noinline__ void regional_transport(cooperative_groups::grid_group grid,int tid,int stride,
 int count,int edge_count,int colors,const int* color_offsets,const int* color_edges,
 const int* offsets,const int* incidence,const kg::Edge* edges,const kg::Node* current,kg::Node* next,
 Proposal* proposals,GasChannelState* channels,kg::Clock* clocks,const kg::Settings& settings,
 const GasModel& model,double dt,double duration,int* map_order,unsigned long long* saturated,
 Control* control,RegionView r,int* error){
 // Bijection for every supported grid/block size. Independent colored edges
 // keep their order, clocks and arithmetic while occupying different blocks.
 const int color_tid=blockIdx.x+threadIdx.x*gridDim.x;
 const double reference=settings.cv*model.reference_temperature_k;
 for(int i=tid;i<count;i+=stride)r.fine_next[i]=current[i];
 grid.sync();
 for(int g=tid;g<r.count;g+=stride){
  for(int f=0;f<6;++f)r.subtree[6*g+f]=0.;
  r.initial[g]=r.next[g]=region_total(g,r,current,settings);
 }
 for(int e=tid;e<edge_count;e+=stride){proposals[e]={};r.face_weight[e]=0.;for(int f=0;f<6;++f)r.fine_flux[6*e+f]=0.;}
 grid.sync(); // face weights are scattered by bundle owners after clearing
 for(int b=tid;b<r.edges;b+=stride){double sum=0.;
  for(int j=r.face_offsets[b];j<r.face_offsets[b+1];++j){int e=r.faces[j];auto t=edges[e];
   double k=channels[e].open?channels[e].effective_area_m2*t.cd*t.stencil_weight/sqrt(t.hydraulic_resistance_factor):0.;
   double effective=k>0?1./sqrt(1./(k*k)+r.access_resistance[e]):0.;r.face_weight[e]=effective;sum+=effective;}
  r.channels[b]={};r.channels[b].open=sum>0.;r.channels[b].effective_area_m2=sum;
  r.proposals[b]={};r.clocks[b]=clocks[r.faces[r.face_offsets[b]]];
 }
 grid.sync();
 if(tid==0){shuffle_kawasaki_maps(r.order,r.colors,model.kawasaki_seed,r.edges?r.clocks[0].batches:0);if(control)++control->mc_transport_sweeps;}
 grid.sync();
 const auto constants=kg::flow_constants(settings);
 for(int k=0;k<r.colors;++k){int c=r.order[k];
  for(int j=r.color_offsets[c]+color_tid;j<r.color_offsets[c+1];j+=stride){int b=r.color_edges[j];
   int ga=r.topology[b].a,gb=r.topology[b].b;
   if(r.free_sweeps&&r.free_nodes[r.members[r.offsets[ga]]]&&r.free_nodes[r.members[r.offsets[gb]]])continue;
   if(r.plans[ga].merged&&r.plans[gb].merged){
    if(r.finite_stages){const auto old_a=r.next[ga],old_b=r.next[gb];
     const auto tr=region_finite_pair(b,r.next,r.topology[b],r.channels[b],r.clocks[b],settings,model,dt,duration,r.proposals[b],r.finite_stages,r.mechanical_only,error);
     if(tr.ok&&(!region_endpoint_packet(ga,r,tr.mass_ab,tr.energy_ab,old_b,tr.mass_ba,tr.energy_ba,settings)||
                !region_endpoint_packet(gb,r,tr.mass_ba,tr.energy_ba,old_a,tr.mass_ab,tr.energy_ab,settings)))atomicExch(error,43);
    }else colored_pair(b,r.next,r.topology[b],r.channels[b],r.clocks[b],settings,model,dt,duration,
     r.proposals[b],nullptr,nullptr,nullptr,saturated,&constants,false);
    const auto& c=r.channels[b];double q[6]{c.transferred_kg,c.transferred_energy_j+c.transferred_kg*reference,
     c.transferred_chemical_j,c.transferred_oxidizer_kg,c.transferred_vapor_kg,c.transferred_latent_j};
    double opposite[6];for(int f=0;f<6;++f)opposite[f]=-q[f];
    if(!r.finite_stages&&(!region_packet(ga,r,opposite,settings)||!region_packet(gb,r,q,settings)))atomicExch(error,43);
   }else for(int kf=r.face_offsets[b];kf<r.face_offsets[b+1];++kf){int e=r.faces[kf];auto edge=edges[e];
    int a=edge.a,bf=edge.b,oa=r.owner[a],ob=r.owner[bf];bool ma=r.plans[oa].merged,mb=r.plans[ob].merged;
    kg::Node pair[2]{ma?r.next[oa]:r.fine_next[a],mb?r.next[ob]:r.fine_next[bf]};
    auto before=channels[e],local=before;double k0=before.open?before.effective_area_m2*edge.cd*edge.stencil_weight/sqrt(edge.hydraulic_resistance_factor):0.;
    double access=(ma?r.port_resistance[a]:0.)+(mb?r.port_resistance[bf]:0.);
    local.effective_area_m2=k0>0?1./sqrt(1./(k0*k0)+access):0.;
    edge.a=0;edge.b=1;edge.cd=1.;edge.stencil_weight=1.;edge.hydraulic_resistance_factor=1.;
    gas_endpoint::Transfer tr;const auto old_a=pair[0],old_b=pair[1];
    if(r.finite_stages)tr=region_finite_pair(e,pair,edge,local,clocks[e],settings,model,dt,duration,proposals[e],r.finite_stages,r.mechanical_only,error);
    else colored_pair(e,pair,edge,local,clocks[e],settings,model,dt,duration,proposals[e],nullptr,nullptr,nullptr,saturated,&constants,false);
    local.effective_area_m2=before.effective_area_m2;channels[e]=local;
    if(!ma)r.fine_next[a]=pair[0];if(!mb)r.fine_next[bf]=pair[1];
    double dm=local.transferred_kg-before.transferred_kg;
    double q[6]{dm,local.transferred_energy_j-before.transferred_energy_j+dm*reference,
      local.transferred_chemical_j-before.transferred_chemical_j,local.transferred_oxidizer_kg-before.transferred_oxidizer_kg,
      local.transferred_vapor_kg-before.transferred_vapor_kg,local.transferred_latent_j-before.transferred_latent_j};
    for(int f=0;f<6;++f)r.fine_flux[6*e+f]=q[f];
    double opposite[6];for(int f=0;f<6;++f)opposite[f]=-q[f];
    if(r.finite_stages){
     if(tr.ok&&ma&&!region_endpoint_packet(oa,r,tr.mass_ab,tr.energy_ab,old_b,tr.mass_ba,tr.energy_ba,settings))atomicExch(error,43);
     if(tr.ok&&mb&&!region_endpoint_packet(ob,r,tr.mass_ba,tr.energy_ba,old_a,tr.mass_ab,tr.energy_ab,settings))atomicExch(error,43);
    }else{
     if(ma&&!region_packet(oa,r,opposite,settings))atomicExch(error,43);
     if(mb&&!region_packet(ob,r,q,settings))atomicExch(error,43);
    }
   }
   if(r.interleaved_mixing&&(model.mixing_diffusivity_m2_s>0.||model.mixing_flow_fraction>0.))
    region_mix_bundle(b,r,edges,proposals,channels,settings,model,dt);
  }
  grid.sync();if(*error)return;
 }
 for(int b=tid;b<r.edges;b+=stride){
  if(r.free_sweeps&&r.free_nodes[r.members[r.offsets[r.topology[b].a]]]&&r.free_nodes[r.members[r.offsets[r.topology[b].b]]])continue;
  if(!r.plans[r.topology[b].a].merged||!r.plans[r.topology[b].b].merged)continue;const auto& c=r.channels[b];double sum=c.effective_area_m2;
  double flux[6]{c.transferred_kg,c.transferred_energy_j+c.transferred_kg*reference,
   c.transferred_chemical_j,c.transferred_oxidizer_kg,c.transferred_vapor_kg,c.transferred_latent_j};
  for(int j=r.face_offsets[b];j<r.face_offsets[b+1];++j){int e=r.faces[j];double w=sum>0?r.face_weight[e]/sum:0.;
   double q[6];for(int f=0;f<6;++f){q[f]=flux[f]*w*r.face_sign[e];r.fine_flux[6*e+f]+=q[f];}
   region_ledger(channels[e],q,duration,reference);
   proposals[e].mass=r.proposals[b].mass*w;proposals[e].rate=proposals[e].mass/dt;
   proposals[e].signed_face_mass=q[0];proposals[e].entrainment_flow_integral=r.proposals[b].entrainment_flow_integral*w;
   if(j==r.face_offsets[b])clocks[e]=r.clocks[b];else ++clocks[e].batches;
  }
 }
 grid.sync();
 for(int g=tid;g<r.count;g+=stride){int start=r.offsets[g],n=r.offsets[g+1]-start;
  if(n==1){next[r.members[start]]=r.next[g];continue;}
  if(!r.plans[g].merged){
   for(int j=r.internal_offsets[g];j<r.internal_offsets[g+1];++j){int e=r.internal_edges[j];
    if(r.finite_stages){
     region_finite_pair(e,r.fine_next,edges[e],channels[e],clocks[e],settings,model,dt,duration,proposals[e],r.finite_stages,r.mechanical_only,error);
     if(r.interleaved_mixing){auto edge=edges[e];edge.area=channels[e].open?channels[e].effective_area_m2:0.;
      if(edge.area>0.)local_pair_mixing(r.fine_next[edge.a],r.fine_next[edge.b],edge,channels[e],settings,model,dt,proposals[e].entrainment_flow_integral/dt);}
    }else colored_pair(e,r.fine_next,edges[e],channels[e],clocks[e],settings,model,dt,duration,proposals[e],nullptr,nullptr,nullptr,saturated,&constants,r.interleaved_mixing);}
   for(int j=start;j<start+n;++j)next[r.members[j]]=r.fine_next[r.members[j]];
   continue;
  }
  kg::Node old[8],out[8];int parent[8];double ext[8][6]{},inside[8][6]{};
  for(int i=0;i<n;++i){int a=r.members[start+i];old[i]=current[a];out[i]=r.fine_next[a];parent[i]=-1;
   for(int p=0;p<i;++p)if(r.members[start+p]==r.tree_parent[a])parent[i]=p;
   for(int j=offsets[a];j<offsets[a+1];++j){int e=incidence[j];if(r.owner[edges[e].a]==r.owner[edges[e].b])continue;
    double sign=edges[e].b==a?1.:-1.;for(int f=0;f<6;++f)ext[i][f]+=sign*r.fine_flux[6*e+f];}
  }
  if(!gas_region::route(n,old,out,parent,ext,inside)){atomicExch(error,41);continue;}
  // The root residual is an explicit check, never discarded as a sink.
  for(int f=0;f<6;++f){double scale=1e-20;for(int i=0;i<n;++i)scale+=fabs(ext[i][f]);
   r.subtree[6*g+f]=inside[0][f];
   const double tolerance=(f==1||f==2||f==5)?1e-8:1e-13;
   if(fabs(inside[0][f])>tolerance+1e-10*scale)atomicExch(error,42);}
  for(int i=1;i<n;++i){int a=r.members[start+i];int e=r.tree_face[a];double sign=edges[e].b==a?1.:-1.,q[6];
    for(int f=0;f<6;++f)q[f]=r.fine_flux[6*e+f]=inside[i][f]*sign;
    region_ledger(channels[e],q,duration,reference);}
  for(int j=r.internal_offsets[g];j<r.internal_offsets[g+1];++j){int e=r.internal_edges[j];
   if(r.finite_stages){
     region_finite_pair(e,r.fine_next,edges[e],channels[e],clocks[e],settings,model,dt,duration,proposals[e],r.finite_stages,r.mechanical_only,error);
     if(r.interleaved_mixing){auto edge=edges[e];edge.area=channels[e].open?channels[e].effective_area_m2:0.;
      if(edge.area>0.)local_pair_mixing(r.fine_next[edge.a],r.fine_next[edge.b],edge,channels[e],settings,model,dt,proposals[e].entrainment_flow_integral/dt);}
    }else colored_pair(e,r.fine_next,edges[e],channels[e],clocks[e],settings,model,dt,duration,proposals[e],nullptr,nullptr,nullptr,saturated,&constants,r.interleaved_mixing);}
  for(int i=0;i<n;++i)next[r.members[start+i]]=r.fine_next[r.members[start+i]];
 }
 grid.sync();if(*error)return;
 // Revisit only free-volume faces, after the costly pore hierarchy has
 // advanced once. dt/N is an internal transport exposure, not a smaller
 // accepted physical step. Every stage conserves all six inventories.
 if(r.free_sweeps&&r.free_colors){
  int steps=r.free_exposure>0.?int(ceil(dt/r.free_exposure)):r.free_sweeps;
  double elapsed=0.;
  for(int pass=0;pass<steps;++pass){
   bool quiet=false;
   if(r.free_quiet&&(pass%8==0)){
    if(tid==0)*r.free_busy=0;grid.sync();
    for(int j=tid;j<r.free_color_offsets[r.free_colors];j+=stride){int e=r.free_color_edges[j];auto edge=edges[e];
     if(!channels[e].open||channels[e].effective_area_m2<=0.)continue;
     double pa=kg::pressure(next[edge.a],settings),pb=kg::pressure(next[edge.b],settings);
     double gap=fabs(pa-pb);
     if(gap>settings.tail_atol_pa||gap>settings.tail_rtol*fmin(pa,pb))atomicExch(r.free_busy,1);
    }
    grid.sync();quiet=*r.free_busy==0;
   }
   const double exposure=quiet?dt-elapsed:dt/steps;
   if(tid==0){shuffle_kawasaki_maps(r.free_order,r.free_colors,model.kawasaki_seed^0x6672656570617373ULL,
      clocks[r.free_color_edges[0]].batches);if(control)++control->mc_transport_sweeps;}
   grid.sync();
   for(int k=0;k<r.free_colors;++k){int c=r.free_order[k];
    for(int j=r.free_color_offsets[c]+color_tid;j<r.free_color_offsets[c+1];j+=stride){int e=r.free_color_edges[j];
     if(r.free_parcel)free_parcel_pair(e,next,edges[e],channels[e],clocks[e],settings,model,exposure,duration,proposals[e],constants,error);
     else region_finite_pair(e,next,edges[e],channels[e],clocks[e],settings,model,exposure,duration,proposals[e],r.finite_stages,true,error);}
    grid.sync();if(*error)return;
   }
   elapsed+=exposure;if(quiet)break;
  }
  for(int e=tid;e<edge_count;e+=stride)if(r.free_nodes[edges[e].a]&&r.free_nodes[edges[e].b])proposals[e].rate=proposals[e].mass/dt;
  grid.sync();
 }
 // Retain fine molecular/eddy exchange, with conditional MC mean flow. Internal
 // membranes retain their molecular exchange. Entrainment uses conditional
 // mean MC flux only, never absolute sampled parcel noise.
 if(!r.interleaved_mixing&&(model.mixing_diffusivity_m2_s>0.||model.mixing_flow_fraction>0.)){
  if(tid==0)shuffle_kawasaki_maps(map_order,colors,model.kawasaki_seed^0x6d6978696e67ULL,clocks[0].batches);
  grid.sync();for(int k=0;k<colors;++k){int c=map_order[k];
   for(int j=color_offsets[c]+color_tid;j<color_offsets[c+1];j+=stride){int e=color_edges[j];auto t=edges[e];t.area=channels[e].open?channels[e].effective_area_m2:0.;
    if(t.area>0&&t.cd>0)local_pair_mixing(next[t.a],next[t.b],t,channels[e],settings,model,dt,proposals[e].entrainment_flow_integral/dt);}
   grid.sync();}
 }
}
} // namespace battery::batched_gas
