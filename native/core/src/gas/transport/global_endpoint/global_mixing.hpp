#pragma once
#include "battery_native/gas/mixing/gas_mixing.hpp"
#ifdef __CUDACC__
#define MIX_HD __host__ __device__
#else
#define MIX_HD
#endif
namespace global_endpoint_mixing {
using namespace battery;
struct Law {kawasaki::Settings settings;double molecular=0.,entrainment=0.;};
// Derivatives hold temperature independent of mass. The global log(m),log(E)
// Jacobian applies the exact LTE chain rule outside this constitutive helper.
struct Value {double g=0.,log_mass_a=0.,log_mass_b=0.,temperature_a=0.,temperature_b=0.,flow=0.;};
MIX_HD inline double temperature_slope(const SurfaceConnectivity& s,int axis,double t){
 const auto& table=s.temperature_log_response;
 if(table.count){if(t<=table.temperature_k[0])return 0.;for(int k=1;k<table.count;++k)if(t<table.temperature_k[k])return (table.value[k]-table.value[k-1])/(table.temperature_k[k]-table.temperature_k[k-1]);return 0.;}
 double theta=(t-s.reference_temperature_k)/s.temperature_scale_k;
 return (geometry_component(s.linear,axis)+2.*geometry_component(s.quadratic,axis)*theta)/s.temperature_scale_k;
}
MIX_HD inline Value evaluate(const kawasaki::Node& a,const kawasaki::Node& b,const kawasaki::Edge& edge,const Law& law,double q){
 Value out{};if(!(edge.area>0.&&edge.cd>0.))return out;const auto& settings=law.settings;
 double ta=kawasaki::temperature(a,settings),tb=kawasaki::temperature(b,settings),diff=ta-tb;
 double diffusivity=law.molecular,da=0.,db=0.;
 if(!edge.molecular_mixing&&settings.thermal_stirring_coefficient!=0.){
  double length=fmin(settings.thermal_stirring_length_m,settings.mixing_length_cap_m),mean=fmax(.5*(ta+tb),1.);
  double raw=length*fabs(diff)/(edge.mixing_length*mean),contrast=fmin(1.,raw),velocity=sqrt(9.81*length*contrast);
  diffusivity+=settings.thermal_stirring_coefficient*length*velocity;
  if(raw>0.&&raw<1.){
   double sign=diff>0.?1.:-1.,dmean=.5*(ta+tb)>1.?.5:0.;
   double factor=settings.thermal_stirring_coefficient*length*.5*sqrt(9.81*length)/sqrt(contrast)*length/edge.mixing_length;
   da=factor*(sign/mean-fabs(diff)*dmean/(mean*mean));db=factor*(-sign/mean-fabs(diff)*dmean/(mean*mean));
  }
 }
 double response=1.,sa=0.,sb=0.;
 if(!edge.molecular_mixing){
  const auto& c=settings.mixing_connectivity;bool forward=ta>=tb,destroyed=c.destruction_damage<=0.;const auto& source=forward?c.endpoint_a:c.endpoint_b;
  double ts=forward?ta:tb,tr=forward?tb:ta;
  double raw=(destroyed?c.destroyed_geometry_reference_logit:c.geometry_reference_logit)+directed_log_response(source,edge.geometry_axis,ts,tr,0.,0.);
  double z=fmax(-40.,fmin(40.,raw)),opening=exp(z),fraction=opening/(1.+opening);
  double base=destroyed?c.destroyed_background_conductance_w_per_k:c.background_conductance_w_per_k,span=destroyed?c.destroyed_active_conductance_w_per_k:c.active_conductance_w_per_k;
  response=base+span*fraction;
  if(raw>-40.&&raw<40.){
   double contrast=geometry_component(source.temperature_contrast,edge.geometry_axis)/source.temperature_scale_k;
   double source_derivative=temperature_slope(source,edge.geometry_axis,ts)+contrast,receiver_derivative=-contrast,factor=span*fraction*(1.-fraction);
   sa=factor*(forward?source_derivative:receiver_derivative);sb=factor*(forward?receiver_derivative:source_derivative);
  }
 }
 double ra=a.mass/a.volume,rb=b.mass/b.volume,prefactor=2.*ra*rb/(ra+rb)*edge.stencil_weight*edge.area/edge.mixing_length;
 double background=prefactor*diffusivity*response;
 out.g=background+law.entrainment*fabs(q);out.log_mass_a=background*rb/(ra+rb);out.log_mass_b=background*ra/(ra+rb);
 out.temperature_a=prefactor*(da*response+diffusivity*sa);out.temperature_b=prefactor*(db*response+diffusivity*sb);out.flow=law.entrainment*(q>0.?1.:q<0.?-1.:0.);
 return out;
}
} // namespace global_endpoint_mixing
#undef MIX_HD
