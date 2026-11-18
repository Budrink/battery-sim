// Private free-gas numerical alternative, included in batched_gas namespace.
// Explicit orifice exposure, conservative adiabatic donor parcel, exact local
// pressure-equality cap. Repeated visits must be qualified against the ODE;
// a single capped visit is NOT a sufficient network flow approximation.
__device__ __noinline__ void free_parcel_pair(int e,kg::Node* nodes,kg::Edge edge,
 GasChannelState& channel,kg::Clock& clock,const kg::Settings& settings,const GasModel& model,
 double dt,double duration,Proposal& proposal,const kg::FlowConstants& constants,int* error){
 const auto draw=clock.batches++;edge.area=channel.open?channel.effective_area_m2:0.;
 if(!(edge.area>0.&&edge.cd>0.))return;
 auto& a=nodes[edge.a];auto& b=nodes[edge.b];
 if(a.solid_capacity!=0.||b.solid_capacity!=0.){atomicExch(error,45);return;}
 bool forward=kg::pressure(a,settings)>=kg::pressure(b,settings);
 auto& d=forward?a:b;auto& r=forward?b:a;
 double mean=fmin(kg::flow(d,r,edge,settings,&constants)*dt,kg::cap(d,r,settings));
 if(!(mean>0.))return;
 double fraction=gas_endpoint::sampled_fraction(mean/d.mass,d.mass,fmin(d.mass,r.mass)/4096.,kg::uniform(kg::mix(model.kawasaki_seed),e,draw,1));
 double dm=d.mass*fraction;
 proposal.entrainment_flow_integral+=mean;
 if(dm==0.)return;
 if(!(dm>0.&&dm<d.mass)){atomicExch(error,45);return;}
 double de=kg::packet_energy(d,dm,settings);
 double q[6]{dm,de,d.chemical*fraction,d.oxidizer*fraction,d.vapor*fraction,d.latent*fraction};
 d.mass-=q[0];r.mass+=q[0];d.energy-=q[1];r.energy+=q[1];d.chemical-=q[2];r.chemical+=q[2];
 d.oxidizer-=q[3];r.oxidizer+=q[3];d.vapor-=q[4];r.vapor+=q[4];d.latent-=q[5];r.latent+=q[5];
 if(!(d.mass>0.&&r.mass>0.&&d.energy>0.&&r.energy>0.&&isfinite(d.energy)&&isfinite(r.energy))){atomicExch(error,45);return;}
 const double sign=forward?1.:-1.;for(int f=0;f<6;++f)q[f]*=sign;
 region_ledger(channel,q,duration,settings.cv*model.reference_temperature_k);
 proposal.mass+=dm;proposal.rate+=dm/dt;proposal.signed_face_mass+=q[0];proposal.sweep_face_mass+=q[0];++clock.events;
}
