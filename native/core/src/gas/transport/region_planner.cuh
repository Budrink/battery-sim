#pragma once
// Bounded local planning, independent for each precomputed connected region.
// No fine material state is stored in this plan; retry/commit copies the plan
// with the transport clocks. No global factorization or map rebuilding.
namespace battery::batched_gas {
__host__ __device__ inline kg::Node region_probe_pressure(kg::Node a,double p,const kg::Settings&s){
 double t=kg::temperature(a,s);a.mass=p*a.volume/(s.R*t);a.energy=(a.solid_capacity+s.cv*a.mass)*t;return a;
}
__host__ __device__ inline void plan_region(int g,RegionView r,const kg::Node* current,const kg::Edge* edges,
 const GasChannelState* channels,const int* offsets,const int* incidence,const kg::Settings&s,double dt){
 auto& plan=r.plans[g];int n=r.offsets[g+1]-r.offsets[g];
 if(n==1){plan.merged=true;++plan.epoch;return;}
 bool available=true;
 for(int j=r.internal_offsets[g];j<r.internal_offsets[g+1];++j){int e=r.internal_edges[j];
  available &= channels[e].open&&fabs(channels[e].effective_area_m2-r.original_area[e])<=1e-12*r.original_area[e];}
 if(!available){plan.merged=false;plan.next_check=0;return;}
 if(!r.adaptive){plan.merged=true;return;}
 ++plan.epoch;
 double low=1e300,high=0.;
 for(int j=r.offsets[g];j<r.offsets[g+1];++j){int a=r.members[j];double p=kg::pressure(current[a],s);low=fmin(low,p);high=fmax(high,p);
  for(int k=offsets[a];k<offsets[a+1];++k){int e=incidence[k];if(!channels[e].open||channels[e].effective_area_m2<=0.)continue;
   int b=edges[e].a==a?edges[e].b:edges[e].a;double other=kg::pressure(current[b],s);low=fmin(low,other);high=fmax(high,other);}}
 const double span=high-low;
 // This tolerance skips ONLY the coarse hierarchy, never the fine physical
 // exchange. Use the solver's existing pressure-tail scale, plus roundoff.
 const double quiet=fmax(1e-9*fmax(high,1.),fmin(s.tail_atol_pa,s.tail_rtol*high));
 if(span<=quiet){plan.merged=false;plan.pressure_span=span;plan.horizon=dt;plan.next_check=plan.epoch+64;return;}
 // A new pressure front wakes the planner immediately, even during a long
 // quiet interval. Small changes reuse the previous bounded local decision.
 bool changed=span>fmax(quiet,2.*plan.pressure_span)||span<.5*plan.pressure_span;
 if(plan.epoch<plan.next_check&&plan.horizon==dt&&!changed)return;
 plan.horizon=dt;plan.pressure_span=span;++plan.refreshes;
 double turnover=0.,slowest=0.;const auto constants=kg::flow_constants(s);
 for(int j=r.internal_offsets[g];j<r.internal_offsets[g+1];++j){int e=r.internal_edges[j];auto edge=edges[e];edge.area=channels[e].effective_area_m2;
  const auto& a=current[edge.a];const auto& b=current[edge.b];
  auto donor=region_probe_pressure(a,high,s),receiver=region_probe_pressure(b,low,s);
  double q=kg::flow(donor,receiver,edge,s,&constants);turnover=fmax(turnover,q*dt/fmin(a.mass,b.mass));
  double p=fmax(1.,.5*(kg::pressure(a,s)+kg::pressure(b,s)));
  donor=region_probe_pressure(a,1.01*p,s);receiver=region_probe_pressure(b,p,s);
  double conductance=kg::flow(donor,receiver,edge,s,&constants)/(.01*p);
  double rate=conductance*(s.R*kg::temperature(a,s)/a.volume+s.R*kg::temperature(b,s)/b.volume);
  slowest=fmax(slowest,rate>0?1./rate:1e300);
 }
 // Hysteresis is numerical work selection, not a fitted physical resistance.
 // n^2 bounds the long relaxation mode of a short chain conservatively.
 plan.merged=turnover>(plan.merged?.1:.2) && slowest*n*n<.1*dt;
 // More potential transfer (driven by pressure contrast) means a shorter
 // replanning interval. No periodic rebuilding of a global graph/map bank.
 unsigned interval=static_cast<unsigned>(fmin(64.,fmax(1.,ceil(.2/fmax(turnover,1e-30)))));
 plan.next_check=plan.epoch+interval;
}
}
