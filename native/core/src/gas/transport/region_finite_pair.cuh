// Included inside battery::batched_gas, after region_ledger.
// Local two-node endpoint only: no global pressure solve or fine projection.
__device__ __noinline__ gas_endpoint::Transfer region_finite_pair(int e,kg::Node* nodes,kg::Edge edge,
 GasChannelState& channel,kg::Clock& clock,const kg::Settings& settings,const GasModel& model,
 double dt,double duration,Proposal& proposal,int stages,bool mechanical_only,int* error){
 edge.area=channel.open?channel.effective_area_m2:0.;
 const auto draw=clock.batches++,seed=kg::mix(model.kawasaki_seed);
 auto tr=gas_endpoint::transfer(nodes[edge.a],nodes[edge.b],edge,settings,dt,stages,4096,
  kg::uniform(seed,e,draw,1),kg::uniform(seed,e,draw,2),true,false,mechanical_only);
 if(!tr.ok){atomicExch(error,44);return tr;}
 double q[6]{tr.mass,tr.energy,tr.chemical,tr.oxidizer,tr.vapor,tr.latent};
 region_ledger(channel,q,duration,settings.cv*model.reference_temperature_k);
 proposal.mass+=tr.gross_mass;proposal.rate+=tr.gross_mass/dt;
 proposal.signed_face_mass+=tr.mass;proposal.sweep_face_mass+=tr.mass;
 proposal.entrainment_flow_integral+=fabs(tr.conditional_mechanical_mass);
 if(tr.visits)++clock.events;
 return tr;
}
__device__ __noinline__ bool region_endpoint_packet(int g,RegionView r,double fm,double fe,
 const kg::Node& donor,double dm,double de,const kg::Settings& settings){
 kg::Node old[8],out[8];const int begin=r.offsets[g],n=r.offsets[g+1]-begin;
 for(int i=0;i<n;++i)old[i]=r.fine_next[r.members[begin+i]];
 double incoming[6]{donor.mass*dm,donor.energy*de,donor.chemical*dm,
  donor.oxidizer*dm,donor.vapor*dm,donor.latent*dm};
 if(!gas_region::endpoint_packet(n,old,fm,fe,incoming,out))return false;
 for(int i=0;i<n;++i)r.fine_next[r.members[begin+i]]=out[i];
 r.next[g]=region_total(g,r,r.fine_next,settings);
 return true;
}
